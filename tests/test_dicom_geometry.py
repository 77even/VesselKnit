# Copyright (c) 2026 Justin
# SPDX-License-Identifier: Apache-2.0

"""Regression tests with generated, single-frame DICOM series."""

import numpy as np
import pytest
import SimpleITK as sitk

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from vesselknit.io import load_reference_image


def _write_series(directory, row, column, step, duplicate=False):
    origin = np.array([17., -13., 29.])
    normal = np.cross(row, column)
    study, series, frame = [generate_uid() for _ in range(3)]
    for instance, k in enumerate([3, 0, 4, 1, 2] + ([2] if duplicate else []), 1):
        # Deliberately make filenames and InstanceNumber unrelated to geometry.
        filename = directory / f"{instance}.dcm"
        sop = generate_uid()
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = sop
        ds = FileDataset(str(filename), {}, file_meta=meta, preamble=bytes(128))
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = sop
        ds.Modality = "CT"
        ds.StudyInstanceUID = study
        ds.SeriesInstanceUID = series
        ds.FrameOfReferenceUID = frame
        ds.InstanceNumber = instance
        ds.ImagePositionPatient = (origin + k * step * normal).tolist()
        ds.ImageOrientationPatient = [round(float(v), 10) for v in (*row, *column)]
        ds.PixelSpacing = [0.8, 1.2]
        ds.SliceThickness = step
        ds.Rows, ds.Columns = 6, 8
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope, ds.RescaleIntercept = 2, -100
        ds.PixelData = np.full((6, 8), k * 30, dtype="<i2").tobytes()
        ds.save_as(str(filename), write_like_original=False)
    return origin, normal


@pytest.mark.parametrize("orientation,step", [
    ("axial", 3.),
    ("sagittal", 5.),
    ("oblique", 14.),
])
@pytest.mark.parametrize("fallback", [False, True], ids=["gdcm", "pydicom"])
def test_load_series_preserves_geometry(tmp_path, monkeypatch, orientation, step, fallback):
    if orientation == "axial":
        row, column = (1, 0, 0), (0, 1, 0)
    elif orientation == "sagittal":
        row, column = (0, 1, 0), (0, 0, -1)
    else:
        row, column = (0.6, 0, -0.8), (0, 1, 0)

    origin, normal = _write_series(tmp_path, row, column, step)
    if fallback:
        monkeypatch.setattr(sitk.ImageSeriesReader, "GetGDCMSeriesIDs", lambda *_: ())
    else:
        assert sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(tmp_path))

    image = load_reference_image(tmp_path)
    assert image.GetSize() == (8, 6, 5)
    np.testing.assert_allclose(image.GetSpacing(), [1.2, 0.8, step], atol=1e-8)
    np.testing.assert_allclose(
        np.reshape(image.GetDirection(), (3, 3)), np.column_stack([row, column, normal])
    )
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image)[:, 0, 0],
                                  np.arange(5) * 60 - 100)
    for k in range(5):
        np.testing.assert_allclose(image.TransformIndexToPhysicalPoint((0, 0, k)),
                                   origin + k * step * normal)
    np.testing.assert_allclose(image.TransformIndexToPhysicalPoint((1, 1, 2)),
                               origin + 2 * step * normal + 1.2 * np.array(row)
                               + 0.8 * np.array(column))


@pytest.mark.parametrize("orientation,step", [
    ("axial", 3.),
    ("sagittal", 5.),
    ("oblique", 14.),
])
@pytest.mark.parametrize("fallback", [False, True], ids=["gdcm", "pydicom"])
def test_deduplicate_coincident_slice_native(tmp_path, monkeypatch, orientation, step, fallback):
    if orientation == "axial":
        row, column = (1, 0, 0), (0, 1, 0)
    elif orientation == "sagittal":
        row, column = (0, 1, 0), (0, 0, -1)
    else:
        row, column = (0.6, 0, -0.8), (0, 1, 0)
    origin, normal = _write_series(tmp_path, row, column, step, duplicate=True)
    if fallback:
        monkeypatch.setattr(sitk.ImageSeriesReader, "GetGDCMSeriesIDs", lambda *_: ())
    else:
        # Real GDCM discovery: duplicate positions can cause it to fall back
        # to InstanceNumber or filename ordering, not spatial ordering.
        assert sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(tmp_path))

    image = load_reference_image(tmp_path)
    _assert_series_geometry(image, origin, row, column, normal, step)


def _assert_series_geometry(image, origin, row, column, normal, step,
                            order=range(5)):
    """Check image geometry AND the physical location of every source plane."""
    assert image.GetSize() == (8, 6, 5)
    np.testing.assert_allclose(image.GetSpacing(), [1.2, 0.8, step], atol=1e-8)
    markers = np.asarray(list(order)) * 60 - 100
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image)[:, 0, 0],
                                  markers)
    # An asymmetric corner check catches wrong in-plane or slice placement
    # even if the output size and spacing happen to look plausible.
    for k, source_index in enumerate(order):
        for x, y in ((0, 0), (7, 0), (0, 5), (7, 5)):
            expected = (origin + source_index * step * normal
                        + x * 1.2 * np.array(row) + y * 0.8 * np.array(column))
            np.testing.assert_allclose(
                image.TransformIndexToPhysicalPoint((x, y, k)),
                expected, atol=1e-8)


@pytest.mark.parametrize("filenames,order", [
    ([2, 4, 5, 6, 1, 3], range(5)),
    ([1, 2, 3, 4, 5, 6], range(5)),
    ([3, 1, 5, 6, 4, 2], range(4, -1, -1)),
], ids=["ascending", "shuffled", "descending"])
def test_deduplicate_retains_valid_order_or_sorts_shuffled(tmp_path, monkeypatch,
                                                          filenames, order):
    row, column, step = (0, 1, 0), (0, 0, -1), 5.
    origin, normal = _write_series(tmp_path, row, column, step, duplicate=True)
    # Deterministically exercise all order paths even when a GDCM version
    # filters the duplicate or returns files already ordered.
    monkeypatch.setattr(sitk.ImageSeriesReader, "GetGDCMSeriesIDs", lambda *_: ("test",))
    paths = tuple(str(tmp_path / f"{k}.dcm") for k in filenames)
    monkeypatch.setattr(sitk.ImageSeriesReader, "GetGDCMSeriesFileNames", lambda *_: paths)
    image = load_reference_image(tmp_path)
    _assert_series_geometry(image, origin, row, column, normal, step, order)
