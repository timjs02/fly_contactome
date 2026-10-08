import asyncio
import sys
from pathlib import Path

import pytest

asyncssh = pytest.importorskip("asyncssh")

CONTACTOME_DIR = Path(__file__).resolve().parents[1]
if str(CONTACTOME_DIR) not in sys.path:
    sys.path.insert(0, str(CONTACTOME_DIR))

from preproc import fetch_mesh_via_sftp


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
