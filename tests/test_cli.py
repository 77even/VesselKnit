# Copyright (c) 2026 Justin
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the CLI's per-input name mapping."""

import numpy as np
import pytest
import SimpleITK as sitk
import vtk
from scipy.ndimage import label

from vesselknit.cli import main
from vesselknit import cli


@pytest.mark.parametrize(
    "paths,names,labels,duplicate",
    [
        (("a/portal.stl", "b/portal.stl"), None, (7, 9), "portal"),
        (("a/portal.stl", "b/portal.stl"), None, (7, 7), "portal"),
        (("a/portal.stl", "b/artery.stl"), ("same", "same"), (7, 9), "same"),
    ],
)
def test_duplicate_names_rejected_before_conversion(
    tmp_path, monkeypatch, capsys, paths, names, labels, duplicate
):
    """Never silently replace the first successful input by name."""
    def fail_if_called(*args, **kwargs):
        pytest.fail("Duplicate names must be rejected before loading the reference")

    monkeypatch.setattr(cli, "load_reference_image", fail_if_called)
    output = tmp_path / "out.nii.gz"
    args = ["--reference", "unused.nii.gz", "--output", str(output)]
    for i, (path, idx) in enumerate(zip(paths, labels)):
        args += ["--stl", path, "--label", str(idx)]
        if names is not None:
            args += ["--name", names[i]]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    stderr = capsys.readouterr().err
    assert f"Duplicate STL name {duplicate!r}" in stderr
    assert all(path in stderr for path in paths)
    assert "--name" in stderr
    assert not output.exists()


def _write_cube(path, bounds):
    path.parent.mkdir(parents=True, exist_ok=True)
    cube = vtk.vtkCubeSource()
    cube.SetBounds(*bounds)
    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(cube.GetOutputPort())
    writer = vtk.vtkSTLWriter()
    writer.SetFileName(str(path))
    writer.SetInputConnection(tri.GetOutputPort())
    assert writer.Write() == 1


@pytest.mark.parametrize(
    "labels,explicit_names",
    [((7, 7), True), ((7, 9), True), ((7, 7), False)],
)
def test_unique_names_keep_both_parts(tmp_path, labels, explicit_names):
    """Distinct name keys allow multiple STL parts with one numeric ID."""
    ref_path = tmp_path / "ref.nii.gz"
    ref = sitk.Image([40, 30, 24], sitk.sitkInt16)
    sitk.WriteImage(ref, str(ref_path))
    paths = [
        tmp_path / "a" / "portal.stl",
        tmp_path / "b" / ("portal.stl" if explicit_names else "portal_b.stl"),
    ]
    _write_cube(paths[0], (4.2, 10.8, 5.2, 11.8, 6.2, 12.8))
    _write_cube(paths[1], (22.2, 30.8, 15.2, 23.8, 10.2, 18.8))

    output = tmp_path / "out.nii.gz"
    args = [
        "--reference", str(ref_path), "--output", str(output),
        "--bridge-radii", "",
    ]
    for path, idx, name in zip(paths, labels, ("portal_a", "portal_b")):
        args += ["--stl", str(path), "--label", str(idx)]
        if explicit_names:
            args += ["--name", name]
    main(args)
    image = sitk.ReadImage(str(output))
    result = sitk.GetArrayFromImage(image)
    expected = np.zeros((24, 30, 40), dtype=np.uint8)
    expected[7:13, 6:12, 5:11] = labels[0]
    expected[11:19, 16:24, 23:31] = labels[1]
    np.testing.assert_array_equal(result, expected)
    assert label(result > 0)[1] == 2
    assert result[9, 8, 7] == labels[0]
    assert result[14, 19, 26] == labels[1]
    assert image.GetSize() == ref.GetSize()
    assert image.GetOrigin() == ref.GetOrigin()
    assert image.GetSpacing() == ref.GetSpacing()
    assert image.GetDirection() == ref.GetDirection()
