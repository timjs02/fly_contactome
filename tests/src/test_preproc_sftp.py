import asyncio
import sys
from pathlib import Path

import pytest

asyncssh = pytest.importorskip("asyncssh")

CONTACTOME_DIR = Path(__file__).resolve().parents[1]
if str(CONTACTOME_DIR) not in sys.path:
    sys.path.insert(0, str(CONTACTOME_DIR))

from preprocessing.sftp_io import fetch_mesh_via_sftp, fetch_via_sftp


class PasswordAuthServer(asyncssh.SSHServer):
    def begin_auth(self, username):
        return True

    def password_auth_supported(self):
        return True

    def validate_password(self, username, password):
        return username == "test-user" and password == "test-password"


def test_fetch_mesh_via_sftp_downloads_requested_paths(tmp_path):
    async def run_transfer():
        remote_root = tmp_path / "remote"
        expected_meshes = {
            "L1": {
                12345: "v 1 2 3\n",
                12346: "v 4 5 6\n",
            },
            "Tm1": {
                54321: "v 7 8 9\n",
            },
        }
        for neuron_type, meshes in expected_meshes.items():
            type_directory = remote_root / neuron_type
            type_directory.mkdir(parents=True)
            for body_id, contents in meshes.items():
                (type_directory / f"{body_id}.obj").write_text(contents, encoding="utf-8")

        host_key = asyncssh.generate_private_key("ssh-ed25519")
        server = await asyncssh.create_server(
            PasswordAuthServer,
            "127.0.0.1",
            0,
            server_host_keys=[host_key],
            sftp_factory=lambda channel: asyncssh.SFTPServer(
                channel,
                chroot=str(remote_root),
            ),
        )

        try:
            port = server.get_port()
            public_key = host_key.export_public_key("openssh").decode("ascii").strip()
            key_type, key_data, *_ = public_key.split()
            known_hosts = tmp_path / "known_hosts"
            known_hosts.write_text(
                f"[127.0.0.1]:{port} {key_type} {key_data}\n",
                encoding="utf-8",
            )

            connection_result = await fetch_mesh_via_sftp(
                {},
                remote_root="/",
                local_root=tmp_path / "unused-local-directory",
                host="127.0.0.1",
                username="test-user",
                password="test-password",
                port=port,
                known_hosts=known_hosts,
            )

            assert connection_result == {}
            assert not (tmp_path / "unused-local-directory").exists()

            downloaded = await fetch_mesh_via_sftp(
                {neuron_type: list(meshes) for neuron_type, meshes in expected_meshes.items()},
                remote_root="/",
                local_root=tmp_path / "downloaded",
                host="127.0.0.1",
                username="test-user",
                password="test-password",
                port=port,
                known_hosts=known_hosts,
            )

            assert set(downloaded) == set(expected_meshes)
            for neuron_type, meshes in expected_meshes.items():
                assert set(downloaded[neuron_type]) == set(meshes)
                for body_id, expected_contents in meshes.items():
                    local_path = Path(downloaded[neuron_type][body_id])
                    assert local_path == tmp_path / "downloaded" / neuron_type / f"{body_id}.obj"
                    assert local_path.read_text(encoding="utf-8") == expected_contents
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run_transfer())


def test_fetch_via_sftp_mirrors_paths_and_maps_transfers(tmp_path):
    async def run_transfer():
        remote_root = tmp_path / "remote"
        # Build a remote tree with nested files, empty dir, and a loose file
        (remote_root / "L1" / "sub" / "empty").mkdir(parents=True)
        (remote_root / "L1" / "a.obj").write_text("v 1 2 3\n", encoding="utf-8")
        (remote_root / "L1" / "note.txt").write_text("hello\n", encoding="utf-8")
        (remote_root / "L1" / "sub" / "b.obj").write_text("v 4 5 6\n", encoding="utf-8")
        (remote_root / "loose.obj").write_text("v 7 8 9\n", encoding="utf-8")

        host_key = asyncssh.generate_private_key("ssh-ed25519")
        server = await asyncssh.create_server(
            PasswordAuthServer,
            "127.0.0.1",
            0,
            server_host_keys=[host_key],
            sftp_factory=lambda channel: asyncssh.SFTPServer(
                channel,
                chroot=str(remote_root),
            ),
        )

        try:
            port = server.get_port()
            public_key = host_key.export_public_key("openssh").decode("ascii").strip()
            key_type, key_data, *_ = public_key.split()
            known_hosts = tmp_path / "known_hosts"
            known_hosts.write_text(
                f"[127.0.0.1]:{port} {key_type} {key_data}\n",
                encoding="utf-8",
            )

            downloaded = tmp_path / "downloaded"
            connection_result = await fetch_via_sftp(
                [Path("/L1"), Path("/loose.obj")],
                local_root=downloaded,
                host="127.0.0.1",
                username="test-user",
                password="test-password",
                port=port,
                known_hosts=known_hosts,
            )

            downloaded_resolved = downloaded.resolve()

            # Root entries kept
            assert connection_result["/L1"] == str(downloaded_resolved / "L1")
            assert connection_result["/loose.obj"] == str(downloaded_resolved / "loose.obj")

            # File entries from progress handler
            assert connection_result["/L1/a.obj"] == str(downloaded_resolved / "L1" / "a.obj")
            assert connection_result["/L1/note.txt"] == str(downloaded_resolved / "L1" / "note.txt")
            assert connection_result["/L1/sub/b.obj"] == str(downloaded_resolved / "L1" / "sub" / "b.obj")
            assert connection_result["/loose.obj"] == str(downloaded_resolved / "loose.obj")

            # Contents and empty dir
            assert (downloaded_resolved / "L1" / "a.obj").read_text(encoding="utf-8") == "v 1 2 3\n"
            assert (downloaded_resolved / "L1" / "note.txt").read_text(encoding="utf-8") == "hello\n"
            assert (downloaded_resolved / "L1" / "sub" / "b.obj").read_text(encoding="utf-8") == "v 4 5 6\n"
            assert (downloaded_resolved / "L1" / "sub" / "empty").is_dir()
            assert not (downloaded_resolved / "L1" / "L1").exists()

            # Empty dirs are not keys (since not reported by transfer)
            for k in connection_result:
                assert not k.endswith("empty/")

        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run_transfer())
