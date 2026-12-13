"""Download a GroupLens zip when the dataset files are missing.

This module is imported by recsys.main and recsys.speed_main. It is not run directly.
"""

import ssl
import urllib.error
import urllib.request
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path

import certifi

from recsys.records import FetchRequest, FetchResult


def archive_directory(dataset_file: str) -> str:
    """Return the directory that should receive a GroupLens zip.

    The zip contains one top folder, and the configured file path already
    includes that folder. Unpacking into the parent of that folder recreates
    the configured path.

    Args:
        dataset_file (str): Absolute path of one file inside the dataset.

    Returns:
        str: Directory two levels above the file, with forward slashes.
    """

    return Path(dataset_file).resolve().parent.parent.as_posix()


def missing_files(required_files: tuple) -> tuple:
    """List required files that are not on disk.

    Args:
        required_files (tuple): Absolute paths that the dataset must contain.

    Returns:
        tuple: Paths that are missing, in the same order.
    """

    return tuple(path for path in required_files if not Path(path).is_file())


class BaseDatasetFetcher(ABC):
    """Fetches one dataset archive.

    Instance attributes:
        name (str): Name of this fetcher.
    """

    def __init__(self, name: str) -> None:
        """Store the fetcher name.

        Args:
            name (str): Name of this fetcher.
        """

        self.name = name

    @abstractmethod
    def run(self, request: FetchRequest) -> FetchResult:
        """Place the dataset on disk when its files are missing.

        Args:
            request (FetchRequest): Zip address, destination, and required files.

        Returns:
            FetchResult: Whether this call downloaded the archive.
        """


class GroupLensFetcher(BaseDatasetFetcher):
    """Downloads and unpacks one GroupLens zip.

    Instance attributes:
        name (str): Name of this fetcher, inherited from BaseDatasetFetcher.
    """

    def run(self, request: FetchRequest) -> FetchResult:
        """Download the zip when a required file is missing.

        An existing dataset is left untouched. The zip is written to a temporary
        file and unpacked only after the download finishes. The temporary file
        is removed after unpacking.

        Args:
            request (FetchRequest): Zip address, destination, and required files.

        Returns:
            FetchResult: downloaded is false when every required file was already present.

        Raises:
            RuntimeError: When download is disabled, the download fails, a zip member
                escapes the destination, or a required file is still missing.
            ValueError: When the request has no files, no URL, or a non-positive timeout.
        """

        if not request.required_files:
            raise ValueError("A dataset fetch needs at least one required file.")
        if request.timeout_seconds < 1:
            raise ValueError("download.timeout_seconds must be at least 1.")
        absent = missing_files(request.required_files)
        if not absent:
            return FetchResult(downloaded=False, extract_dir=request.extract_dir)
        if not request.auto_download:
            raise RuntimeError(
                "Dataset files are missing and auto_download is false. Download "
                + request.zip_url
                + " and unpack it so these files exist: "
                + ", ".join(absent)
            )
        if not request.zip_url:
            raise ValueError("The dataset zip URL is empty.")
        extract_dir = Path(request.extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        partial = extract_dir / ".dataset.zip.partial"
        print("Downloading", request.zip_url, flush=True)
        try:
            self._download(request.zip_url, partial, request.timeout_seconds, request.user_agent)
        except RuntimeError as exc:
            raise RuntimeError(
                str(exc)
                + " You can download the zip in a browser and unpack it into "
                + request.extract_dir
                + "."
            ) from exc
        self._extract(partial, extract_dir)
        partial.unlink()
        still_missing = missing_files(request.required_files)
        if still_missing:
            raise RuntimeError(
                "The archive unpacked, but these files are missing: " + ", ".join(still_missing)
            )
        print("Dataset ready in", request.extract_dir, flush=True)
        return FetchResult(downloaded=True, extract_dir=request.extract_dir)

    def _download(self, zip_url: str, destination: Path, timeout_seconds: int, user_agent: str) -> None:
        """Write the zip to a temporary file.

        Args:
            zip_url (str): Address of the zip archive.
            destination (Path): Temporary file to write.
            timeout_seconds (int): Seconds to wait for the next chunk.
            user_agent (str): User-Agent header.

        Raises:
            RuntimeError: When the download fails. A partial file is removed.
        """

        download_request = urllib.request.Request(zip_url, headers={"User-Agent": user_agent})
        context = ssl.create_default_context(cafile=certifi.where())
        try:
            with urllib.request.urlopen(download_request, timeout=timeout_seconds, context=context) as response:
                with destination.open("wb") as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
        except urllib.error.URLError as exc:
            if destination.is_file():
                destination.unlink()
            raise RuntimeError("Could not download " + zip_url + ". " + str(exc)) from exc

    def _extract(self, archive: Path, extract_dir: Path) -> None:
        """Unpack a zip after rejecting members that leave the destination.

        Args:
            archive (Path): Zip file to unpack.
            extract_dir (Path): Directory that must contain every member.

        Raises:
            RuntimeError: When the file is not a zip or a member escapes the destination.
        """

        root = extract_dir.resolve()
        try:
            with zipfile.ZipFile(archive) as bundle:
                for member in bundle.infolist():
                    self._member_target(root, member.filename)
                bundle.extractall(root)
        except zipfile.BadZipFile as exc:
            raise RuntimeError("Downloaded file is not a zip archive.") from exc

    def _member_target(self, root: Path, member_name: str) -> Path:
        """Resolve one zip member and reject paths outside the destination.

        Args:
            root (Path): Destination directory.
            member_name (str): Path stored inside the zip.

        Returns:
            Path: Absolute path of the member inside the destination.

        Raises:
            RuntimeError: When the member is absolute or escapes the destination.
        """

        if member_name.startswith("/") or member_name.startswith("\\") or (len(member_name) >= 2 and member_name[1] == ":"):
            raise RuntimeError("Zip member is an absolute path: " + member_name)
        target = (root / member_name).resolve()
        if target != root and root not in target.parents:
            raise RuntimeError("Zip member escapes the dataset directory: " + member_name)
        return target
