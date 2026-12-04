"""Checks for docker/host-gpu: the host check accepts a supported Jetson or x86_64 host
and names what is wrong with any other, and the root Dockerfile keeps its HOST_GPU parts.

    python3 -m unittest discover -s docker/host-gpu -p 'test_*.py'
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
        for arg in ('ARG BASE=uniflexai/base_image:latest', 'ARG HOST_GPU=0', 'ARG HOST_ARCH',
                    'ARG HOST_GPU_CUDA=', 'ARG WITH_APP=1', 'FROM ${BASE} AS build', 'FROM image-${HOST_GPU}'):
            self.assertIn(arg, ROOT_DOCKERFILE)

    def test_the_entrypoint_checks_the_mounts_only_in_a_host_gpu_image(self):
        self.assertIn('if [[ -n "${TINYNAV_HOST_GPU:-}" && "${TINYNAV_SKIP_GPU_CHECK:-0}" != 1 ]]', ROOT_DOCKERFILE)
        image = ROOT_DOCKERFILE.split('FROM build AS image-1', 1)[1]
        self.assertIn('ENV TINYNAV_HOST_GPU=', image)
        self.assertIn('LABEL org.tinynav.host-gpu="cuda-${HOST_GPU_CUDA} ', image)  # run.sh reads it


class HostCheck(unittest.TestCase):
    """host_check.sh against a fake host tree (TINYNAV_HOST_ROOT) and a fake dpkg-query."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'host'
        self.dpkg = Path(self.tmp.name) / 'dpkg-query'
        self.jetson()

    def tearDown(self):
        self.tmp.cleanup()

    def common(self, arch, cuda, trt):
        self.arch = arch
        lib = self.root / f'usr/lib/{arch}-linux-gnu'
        lib.mkdir(parents=True)
        for name in ('libnvinfer.so', 'libnvinfer.so.10', 'libnvinfer.so.10.3.0', 'libnvinfer_plugin.so.10',
                     'libnvinfer_builder_resource.so.10.3.0', 'libnvonnxparser.so.10', 'libcudnn.so.9',
                     'libcudnn_ops.so.9', 'libcudnn_engines_precompiled.so.9.3.0', 'libcudart.so.12',
                     'libnvinfer.so.10.bak-old'):
            (lib / name).touch()
        (self.root / f'usr/local/cuda-{cuda}').mkdir(parents=True)
        site = self.root / 'usr/lib/python3.10/dist-packages'
        for name in ('tensorrt', 'tensorrt_lean', 'tensorrt_dispatch', 'tensorrt-10.3.0.dist-info', 'tensorrt_old'):
            (site / name).mkdir(parents=True)
        (site / 'tensorrt/__init__.py').touch()
        (site / 'numpy').mkdir()
        bin_dir = self.root / 'usr/src/tensorrt/bin'
        bin_dir.mkdir(parents=True)
        (bin_dir / 'trtexec').touch(mode=0o755)
        (self.root / 'etc').mkdir()
        self.trt(trt)

    def jetson(self):
        self.common('aarch64', '12.6', '10.3.0.30-1+cuda12.5')
        self.release('# R36 (release), REVISION: 4.3, GCID: 38968081, BOARD: generic, EABI: aarch64, DATE: x')

    def x86(self):
        self.common('x86_64', '12.8', '10.13.0.35-1+cuda12.9')
        (self.root / 'etc/os-release').write_text('NAME="Ubuntu"\nVERSION_ID="22.04"\n')

    def fresh(self, platform):
        self.tearDown()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'host'
        self.dpkg = Path(self.tmp.name) / 'dpkg-query'
        platform()

    def release(self, line):
        (self.root / 'etc/nv_tegra_release').write_text(line + '\n')

    def trt(self, version):
        self.dpkg.write_text('#!/bin/sh\nprintf "%s" "{}"\n'.format(version) if version else '#!/bin/sh\nexit 1\n')
        self.dpkg.chmod(0o755)

    def run_check(self, *args):
        env = dict(os.environ, TINYNAV_HOST_ROOT=str(self.root), DPKG_QUERY=str(self.dpkg), TINYNAV_ARCH=self.arch)
        return subprocess.run(['bash', str(HERE / 'host_check.sh'), *args], capture_output=True, text=True, env=env)

    def test_a_supported_jetson(self):
        result = self.run_check('--no-docker')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('✅ L4T R36.4.3', result.stdout)
        self.assertEqual(self.run_check('--build-args').stdout.split(),
                         ['--build-arg', 'HOST_ARCH=aarch64', '--build-arg', 'HOST_GPU_CUDA=12.6'])

    def test_any_tensorrt_10_since_everything_comes_from_the_host(self):
        self.trt('10.7.0.23-1+cuda12.6')
        self.assertEqual(self.run_check('--no-docker').returncode, 0)

    def test_a_supported_x86_64_host(self):
        self.fresh(self.x86)
        result = self.run_check('--no-docker')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('✅ Ubuntu 22.04', result.stdout)
        self.assertIn('✅ CUDA 12.8', result.stdout)
        self.assertEqual(self.run_check('--build-args').stdout.split(),
                         ['--build-arg', 'HOST_ARCH=x86_64', '--build-arg', 'HOST_GPU_CUDA=12.8'])
        mounts = self.run_check('--mounts').stdout.split()
        self.assertEqual(mounts[0], '/usr/local/cuda-12.8:/usr/local/cuda-12.8:ro')
        self.assertIn('/usr/lib/x86_64-linux-gnu/libcudnn.so.9:/usr/lib/x86_64-linux-gnu/libcudnn.so.9:ro', mounts)

    def test_x86_64_cuda_is_the_one_usr_local_cuda_points_to(self):
        self.fresh(self.x86)
        (self.root / 'usr/local/cuda-12.4').mkdir()
        result = self.run_check('--no-docker')  # two CUDA 12 and no link: which one?
        self.assertEqual(result.returncode, 1)
        self.assertIn('no CUDA 12', result.stdout)
        (self.root / 'usr/local/cuda').symlink_to('/usr/local/cuda-12.4')
        self.assertIn('HOST_GPU_CUDA=12.4', self.run_check('--build-args').stdout)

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

    def test_trtexec_in_usr_bin_is_mounted_too(self):
        # TensorRT 10.14+ debs: /usr/src/tensorrt/bin/trtexec is a symlink to /usr/bin/trtexec
        self.assertNotIn('/usr/bin/trtexec:/usr/bin/trtexec:ro', self.run_check('--mounts').stdout.split())
        self.fresh(self.x86)
        (self.root / 'usr/bin').mkdir(parents=True)
        (self.root / 'usr/bin/trtexec').touch(mode=0o755)
        trtexec = self.root / 'usr/src/tensorrt/bin/trtexec'
        trtexec.unlink()
        trtexec.symlink_to(self.root / 'usr/bin/trtexec')
        self.assertEqual(self.run_check('--no-docker').returncode, 0)
        mounts = self.run_check('--mounts').stdout.split()
        self.assertIn('/usr/src/tensorrt/bin:/usr/src/tensorrt/bin:ro', mounts)
        self.assertIn('/usr/bin/trtexec:/usr/bin/trtexec:ro', mounts)

    def check_says(self, platform, cases):
        for spoil, said in cases:
            self.fresh(platform)
            spoil()
            result = self.run_check('--no-docker')
            self.assertEqual(result.returncode, 1, said)
            self.assertIn(said, result.stdout)
            self.assertIn('use the default build', result.stdout)
            self.assertEqual(self.run_check('--mounts').returncode, 1)
            self.assertEqual(self.run_check('--mounts').stdout, '')  # nothing to mount on a bad host
            self.assertEqual(self.run_check('--build-args').returncode, 1)  # build.sh falls back

    def test_unsupported_jetsons_say_why(self):
        self.check_says(self.jetson, [
            (lambda: self.release('# R35 (release), REVISION: 6.0, GCID: 1'), 'needs R36.4'),
            (lambda: self.release('# R36 (release), REVISION: 3.0, GCID: 1'), 'needs R36.4'),
            (lambda: (self.root / 'usr/lib/python3.10/dist-packages/tensorrt/__init__.py').unlink(),
             'sudo apt install python3-libnvinfer'),
            (lambda: (self.root / 'usr/src/tensorrt/bin/trtexec').unlink(), 'sudo apt install libnvinfer-bin'),
            (lambda: self.trt(''), 'libnvinfer10) is not installed'),
            (lambda: (self.root / 'usr/lib/aarch64-linux-gnu/libcudnn.so.9').unlink(),
             'no /usr/lib/aarch64-linux-gnu/libcudnn.so.9'),
            (lambda: (self.root / 'usr/local/cuda-12.6').rmdir(), 'CUDA 12.6'),
            (lambda: (self.root / 'etc/nv_tegra_release').unlink(), 'not a Jetson'),
        ])

    def test_unsupported_x86_64_hosts_say_why(self):
        self.check_says(self.x86, [
            (lambda: (self.root / 'etc/os-release').write_text('VERSION_ID="24.04"\n'), 'needs Ubuntu 22.04'),
            (lambda: (self.root / 'usr/local/cuda-12.8').rmdir(), 'no CUDA 12'),
            (lambda: self.trt('10.13.0.35-1+cuda13.0'), 'not built for CUDA 12'),
            (lambda: self.trt(''), 'libnvinfer10) is not installed'),
            (lambda: (self.root / 'usr/lib/x86_64-linux-gnu/libcudnn.so.9').unlink(),
             'no /usr/lib/x86_64-linux-gnu/libcudnn.so.9'),
            (lambda: (self.root / 'usr/src/tensorrt/bin/trtexec').unlink(), 'sudo apt install libnvinfer-bin'),
        ])

    def test_other_machines_are_not_supported(self):
        self.arch = 'riscv64'
        result = self.run_check('--no-docker')
        self.assertEqual(result.returncode, 1)
        self.assertIn('supports Jetson (aarch64) and x86_64', result.stdout)


if __name__ == '__main__':
    unittest.main()
