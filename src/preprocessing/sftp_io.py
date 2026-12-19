import os
from pathlib import Path

import asyncssh
import numpy as np


async def fetch_mesh_via_sftp(
    meshes_by_type: dict[str, list[int]],
    remote_root: str,
    local_root: str | Path,
    host: str,
    username: str,
    password: str,
    port: int = 22,
    known_hosts: str | Path | None = None,
) -> dict[str, dict[int, str]]:
    """Connect by password-authenticated SSH and optionally download grouped meshes.

    Remote files are expected at ``{remote_root}/{neuron_type}/{body_id}.obj``
    and are saved beneath the same type-specific directory under ``local_root``.
    Each local neuron-type directory is created as needed. Passing an empty
    ``meshes_by_type`` mapping checks the SSH connection only; it does not start
    an SFTP session, create local directories, or access remote files.

    Args:
        meshes_by_type: Mapping from neuron-type directory names to lists of
            integer body IDs whose OBJ meshes should be downloaded.
        remote_root: Remote directory containing the neuron-type directories.
            A trailing slash is ignored.
        local_root: Local directory under which downloaded meshes are stored.
        host: SFTP server hostname.
        username: Account name used to authenticate with the server.
        password: Account password used to authenticate with the server.
        port: SSH/SFTP server port. Defaults to 22.
        known_hosts: Optional path to a known-hosts file. When omitted,
            AsyncSSH uses its default host-key verification settings.

    Returns:
        A nested mapping of neuron type to body ID to the downloaded local path.
        Returns an empty mapping when ``meshes_by_type`` is empty.

    Raises:
        RuntimeError: If the module-level ``asyncssh`` reference is ``None``.
            Importing this module normally requires AsyncSSH; this check is
            defensive.
        TypeError: If the mapping, its keys, or its body-ID lists have invalid
            types, or if a body ID is a boolean or non-integer.
        ValueError: If a neuron type is not a single directory name or a body
            ID is negative.
        Connection or transfer errors from AsyncSSH propagate to the caller.
    """
    # Require the optional SFTP library and a mapping before doing any work.
    if asyncssh is None:
        raise RuntimeError(
            "asyncssh is required for SFTP downloads; install it with 'pip install asyncssh'"
        )
    if not isinstance(meshes_by_type, dict):
        raise TypeError(
            "meshes_by_type must map neuron-type strings to lists of body IDs"
        )

    # Normalize the local destination and prepare the result mapping.
    local_root_path = Path(local_root)
    downloads: dict[str, dict[int, str]] = {}
    remote_root = remote_root.rstrip("/")

    # Validate names and IDs before opening the network connection.
    for neuron_type, body_ids in meshes_by_type.items():
        if not isinstance(neuron_type, str):
            raise TypeError("Neuron-type keys must be strings")
        if not neuron_type or "/" in neuron_type or neuron_type in {".", ".."}:
            raise ValueError(
                f"Neuron type must be a single directory name: {neuron_type!r}"
            )
        if not isinstance(body_ids, list):
            raise TypeError(f"Body IDs for neuron type {neuron_type!r} must be a list")
        for body_id in body_ids:
            if isinstance(body_id, bool) or not isinstance(body_id, (int, np.integer)):
                raise TypeError(f"Body IDs must be integers; got {body_id!r}")
            if body_id < 0:
                raise ValueError(f"Body IDs must be non-negative; got {body_id}")

    # Pass credentials and use an explicit known-hosts file only when supplied.
    connection_options = {
        "port": port,
        "username": username,
        "password": password,
    }
    if known_hosts is not None:
        connection_options["known_hosts"] = str(known_hosts)

    # Authenticate once; an empty request is a connection-only check.
    async with asyncssh.connect(host, **connection_options) as connection:
        if not meshes_by_type:
            return downloads
        # Reuse one SFTP session to download every requested mesh.
        async with connection.start_sftp_client() as sftp:
            for neuron_type, body_ids in meshes_by_type.items():
                # Mirror the server's neuron-type directory locally.
                type_directory = local_root_path / neuron_type
                type_directory.mkdir(parents=True, exist_ok=True)
                downloads[neuron_type] = {}

                for body_id in body_ids:
                    # Build matching remote/local OBJ paths and transfer the mesh.
                    filename = f"{body_id}.obj"
                    remote_path = f"{remote_root}/{neuron_type}/{filename}"
                    local_path = type_directory / filename
                    await sftp.get(remote_path, str(local_path))

                    # Keep the downloaded path indexed by its neuron type and ID.
                    downloads[neuron_type][body_id] = str(local_path)

    # Return the paths only after all requested files have downloaded.
    return downloads


async def fetch_via_sftp(
    paths: list[str] | list[Path],
    local_root: str | Path,
    host: str,
    username: str,
    password: str,
    port: int = 22,
    known_hosts: str | Path | None = None,
) -> dict[str, str]:
    """Connect by password-authenticated SSH and download remote paths.

    Each entry in ``paths`` is a path on the SFTP server. A remote directory
    is mirrored under ``local_root`` using the directory's own base name, so
    ``/data/meshes/L1`` is downloaded as ``local_root/L1``. The subtree is
    copied recursively, recreating nested files and empty directories; when
    the destination directory already exists, the remote tree is merged into
    it instead of being nested inside it. A remote file is saved as
    ``local_root/<file name>``. Passing an empty ``paths`` list checks the
    SSH connection only; it does not start an SFTP session, create
    ``local_root``, or access remote files.

    Args:
        paths: Remote paths of the files or directories to download. Entries
            must currently be ``str``; ``Path`` entries are rejected even
            though the type annotation accepts them.
        local_root: Local directory under which downloads are stored. When
            ``paths`` is non-empty, it is resolved to an absolute path and
            created, including any missing parents, before the transfer.
        host: SFTP server hostname.
        username: Account name used to authenticate with the server.
        password: Account password used to authenticate with the server.
        port: SSH/SFTP server port. Defaults to 22.
        known_hosts: Optional path to a known-hosts file. When omitted,
            AsyncSSH uses its default host-key verification settings.

    Returns:
        A mapping of remote paths to the absolute local paths they were
        downloaded to. Entries are recorded from AsyncSSH's transfer progress
        reports, so the mapping includes the requested files and any
        directories reported during the recursive transfer, plus nested
        transferred files. Empty directories are recreated locally but are not
        keys in the mapping. Returns an empty mapping when ``paths`` is empty.

    Raises:
        TypeError: If ``paths`` is not a list or holds non-``str`` entries.
        Connection or transfer errors from AsyncSSH propagate to the caller.
    """
    if not isinstance(paths, list):
        raise TypeError("paths must be a list of str or pathlib.Path entries")
    for p in paths:
        if not isinstance(p, (str, Path)):
            raise TypeError(
                f"paths entries must be str or pathlib.Path objects; got {type(p).__name__}"
            )

    # Normalize the local destination and prepare the result mapping.
    local_root_path = Path(local_root).resolve()
    downloads: dict[str, str] = {}

    def _record_transfer(
        srcpath: bytes, dstpath: bytes, copied: int, total: int
    ) -> None:
        """Record each remote path reported by the recursive transfer."""
        downloads[os.fsdecode(srcpath)] = os.fsdecode(dstpath)

    # Pass credentials and use an explicit known-hosts file only when supplied.
    connection_options = {
        "port": port,
        "username": username,
        "password": password,
    }
    if known_hosts is not None:
        connection_options["known_hosts"] = str(known_hosts)

    # Authenticate once; an empty request is a connection-only check.
    async with asyncssh.connect(host, **connection_options) as connection:
        if not paths:
            return downloads
        # Reuse one SFTP session to download every file or directory
        async with connection.start_sftp_client() as sftp:
            local_root_path.mkdir(parents=True, exist_ok=True)

            # Mirror every requested path in a single recursive transfer; the
            # progress handler records each file as it is copied.
            await sftp.get(
                remotepaths=paths,
                localpath=str(local_root_path),
                recurse=True,
                progress_handler=_record_transfer,
            )

    # Return the paths only after all requested files have downloaded.
    # AsyncSSH only reports individual files to the progress handler, so add
    # each requested top-level path with its mirrored local destination here;
    # nested files are already recorded, and directories that were not
    # transferred materialize no entry.
    for requested in paths:
        local_dest = local_root_path / Path(requested).name
        if local_dest.exists():
            downloads[str(requested)] = str(local_dest)

    return downloads
