"""Checks for docker/jetson-host-gpu: the host check accepts a supported Jetson and names
what is wrong with any other, and the root Dockerfile keeps its HOST_GPU parts.

    python3 -m unittest discover -s docker/jetson-host-gpu -p 'test_*.py'
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT_DOCKERFILE = (HERE.parents[1] / 'Dockerfile').read_text()


class RootDockerfile(unittest.TestCase):
    """What build.sh and run.sh rely on in the root Dockerfile."""

    def test_host_gpu_build_arguments(self):
        for arg in ('ARG BASE=uniflexai/base_image:latest', 'ARG HOST_GPU=0', 'ARG HOST_GPU_CUDA=',
                    'ARG WITH_APP=1', 'FROM ${BASE} AS build', 'FROM image-${HOST_GPU}'):
            self.assertIn(arg, ROOT_DOCKERFILE)

    def test_the_entrypoint_checks_the_mounts_only_in_a_host_gpu_image(self):
        self.assertIn('if [[ -n "${TINYNAV_HOST_GPU:-}" && "${TINYNAV_SKIP_GPU_CHECK:-0}" != 1 ]]', ROOT_DOCKERFILE)
        self.assertIn('ENV TINYNAV_HOST_GPU=', ROOT_DOCKERFILE.split('FROM build AS image-1', 1)[1])


class HostCheck(unittest.TestCase):
    """host_check.sh against a fake host tree (TINYNAV_HOST_ROOT) and a fake dpkg-query."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'host'
        lib = self.root / 'usr/lib/aarch64-linux-gnu'
        lib.mkdir(parents=True)
        for name in ('libnvinfer.so', 'libnvinfer.so.10', 'libnvinfer.so.10.3.0', 'libnvinfer_plugin.so.10',
                     'libnvinfer_builder_resource.so.10.3.0', 'libnvonnxparser.so.10', 'libcudnn.so.9',
                     'libcudnn_ops.so.9', 'libcudnn_engines_precompiled.so.9.3.0', 'libcudart.so.12',
                     'libnvinfer.so.10.bak-old'):
            (lib / name).touch()
        (self.root / 'usr/local/cuda-12.6').mkdir(parents=True)
        site = self.root / 'usr/lib/python3.10/dist-packages'
        for name in ('tensorrt', 'tensorrt_lean', 'tensorrt_dispatch', 'tensorrt-10.3.0.dist-info', 'tensorrt_old'):
            (site / name).mkdir(parents=True)
        (site / 'tensorrt/__init__.py').touch()
        (site / 'numpy').mkdir()
        bin_dir = self.root / 'usr/src/tensorrt/bin'
        bin_dir.mkdir(parents=True)
        (bin_dir / 'trtexec').touch(mode=0o755)
        (self.root / 'etc').mkdir()
        self.release('# R36 (release), REVISION: 4.3, GCID: 38968081, BOARD: generic, EABI: aarch64, DATE: x')
        self.dpkg = Path(self.tmp.name) / 'dpkg-query'
        self.trt('10.3.0.30-1+cuda12.5')

    def tearDown(self):
        self.tmp.cleanup()

    def release(self, line):
        (self.root / 'etc/nv_tegra_release').write_text(line + '\n')

    def trt(self, version):
        self.dpkg.write_text('#!/bin/sh\nprintf "%s" "{}"\n'.format(version) if version else '#!/bin/sh\nexit 1\n')
        self.dpkg.chmod(0o755)

    def run_check(self, *args, arch='aarch64'):
        env = dict(os.environ, TINYNAV_HOST_ROOT=str(self.root), DPKG_QUERY=str(self.dpkg), TINYNAV_ARCH=arch)
        return subprocess.run(['bash', str(HERE / 'host_check.sh'), *args], capture_output=True, text=True, env=env)

    def test_a_supported_jetson(self):
        result = self.run_check('--no-docker')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('✅ L4T R36.4.3', result.stdout)
        self.assertEqual(self.run_check('--build-args').stdout.split(),
                         ['--build-arg', 'HOST_GPU_CUDA=12.6'])

    def test_any_tensorrt_10_since_everything_comes_from_the_host(self):
        self.trt('10.7.0.23-1+cuda12.6')
        self.assertEqual(self.run_check('--no-docker').returncode, 0)

    def test_mounts_are_the_host_tensorrt_cudnn_and_cuda_read_only(self):
        mounts = self.run_check('--mounts').stdout.split()
        lib = '/usr/lib/aarch64-linux-gnu/'
        site = '/usr/lib/python3.10/dist-packages/'
        self.assertEqual(mounts[0], '/usr/local/cuda-12.6:/usr/local/cuda-12.6:ro')
        paths = [m.split(':')[0] for m in mounts[1:]]
        self.assertEqual(sorted(p.removeprefix(lib) for p in paths if p.startswith(lib)),
                         ['libcudnn.so.9', 'libcudnn_engines_precompiled.so.9.3.0', 'libcudnn_ops.so.9',
                          'libnvinfer.so', 'libnvinfer.so.10', 'libnvinfer.so.10.3.0',
                          'libnvinfer_builder_resource.so.10.3.0', 'libnvinfer_plugin.so.10',
                          'libnvonnxparser.so.10'])
        self.assertEqual(sorted(p.removeprefix(site) for p in paths if p.startswith(site)),
                         ['tensorrt', 'tensorrt-10.3.0.dist-info', 'tensorrt_dispatch', 'tensorrt_lean'])
        self.assertIn('/usr/src/tensorrt/bin', paths)
        self.assertTrue(all(m.endswith(':ro') and str(self.root) not in m for m in mounts))

    def test_unsupported_hosts_say_why(self):
        cases = [
            (lambda: self.release('# R35 (release), REVISION: 6.0, GCID: 1'), 'needs R36.4'),
            (lambda: self.release('# R36 (release), REVISION: 3.0, GCID: 1'), 'needs R36.4'),
            (lambda: (self.root / 'usr/lib/python3.10/dist-packages/tensorrt/__init__.py').unlink(),
             'sudo apt install python3-libnvinfer'),
            (lambda: (self.root / 'usr/src/tensorrt/bin/trtexec').unlink(), 'sudo apt install libnvinfer-bin'),
            (lambda: self.trt(''), 'libnvinfer10) is not installed'),
            (lambda: (self.root / 'usr/lib/aarch64-linux-gnu/libcudnn.so.9').unlink(), 'no /usr/lib/aarch64-linux-gnu/libcudnn.so.9'),
            (lambda: (self.root / 'usr/local/cuda-12.6').rmdir(), 'CUDA 12.6'),
            (lambda: (self.root / 'etc/nv_tegra_release').unlink(), 'not a Jetson'),
        ]
        for spoil, said in cases:
            self.tearDown()
            self.setUp()
            spoil()
            result = self.run_check('--no-docker')
            self.assertEqual(result.returncode, 1, said)
            self.assertIn(said, result.stdout)
            self.assertEqual(self.run_check('--mounts').returncode, 1)
            self.assertEqual(self.run_check('--mounts').stdout, '')  # nothing to mount on a bad host
        result = self.run_check('--no-docker', arch='x86_64')
        self.assertIn('not a Jetson (aarch64)', result.stdout)


if __name__ == '__main__':
    unittest.main()
