# Copyright (c) 2026 Justin
# SPDX-License-Identifier: Apache-2.0

"""
I/O utilities for loading reference images and saving NIfTI files.

Supports:
- DICOM series loading (GDCM + pydicom fallback)
- NIfTI file loading
- NIfTI saving with spatial metadata preservation
"""

import os
import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np

try:
    import SimpleITK as sitk
except ImportError:
    raise ImportError("SimpleITK is required. Install with: pip install SimpleITK")

logger = logging.getLogger(__name__)


def load_reference_image(
    path: Union[str, Path],
) -> sitk.Image:
    """
    Load a reference image from a DICOM directory or NIfTI file.

    Automatically detects the input type:
    - Directory → DICOM series (uses read_dicom_series)
    - .nii / .nii.gz file → NIfTI (uses SimpleITK)

    Args:
        path: Path to DICOM directory or NIfTI file

    Returns:
        SimpleITK Image with full spatial metadata

    Raises:
        FileNotFoundError: If path does not exist
        ValueError: If path type is not recognized or loading fails
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")

    if path.is_dir():
        return _load_dicom(path)
    elif path.is_file() and (
        path.suffix == ".nii" or path.name.lower().endswith(".nii.gz")
    ):
        return _load_nifti(path)
    else:
        raise ValueError(
            f"Unrecognized path type: {path}. "
            "Expected a DICOM directory or a .nii/.nii.gz file."
        )


def save_nifti(
    mask_array: np.ndarray,
    reference_image: sitk.Image,
    output_path: Union[str, Path],
) -> None:
    """
    Save a numpy mask array as NIfTI with spatial metadata from a reference image.

    Args:
        mask_array: numpy array with shape (z, y, x). This matches the
                    convention returned by ``stl_to_mask`` and SimpleITK's
                    ``GetArrayFromImage``.
        reference_image: SimpleITK image providing spatial metadata
                        (origin, spacing, direction)
        output_path: Output file path (.nii or .nii.gz)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create SimpleITK image from array
    # numpy (z, y, x) → SimpleITK (x, y, z) via GetImageFromArray
    img = sitk.GetImageFromArray(mask_array)

    # Copy spatial metadata from reference
    img.SetOrigin(reference_image.GetOrigin())
    img.SetSpacing(reference_image.GetSpacing())
    img.SetDirection(reference_image.GetDirection())

    # Use compression for .nii.gz
    use_compression = str(output_path).endswith(".gz")

    sitk.WriteImage(img, str(output_path), use_compression)
    logger.info(f"Saved NIfTI: {output_path} (shape={mask_array.shape}, "
                f"dtype={mask_array.dtype})")


def _load_nifti(path: Path) -> sitk.Image:
    """Load a NIfTI file via SimpleITK."""
    image = sitk.ReadImage(str(path))
    logger.info(
        f"Loaded NIfTI: {path.name}, size={image.GetSize()}, "
        f"spacing=[{image.GetSpacing()[0]:.4f}, "
        f"{image.GetSpacing()[1]:.4f}, {image.GetSpacing()[2]:.4f}]"
    )
    return image


def _slice_positions(headers):
    """Project classic, parallel slice origins onto a common patient-space normal.

    Return None if geometry is incomplete or inconsistent. In that case it is
    unsafe to drop files or to mix geometric and non-geometric sort keys.
    """
    normal = reference_orientation = None
    series_uids = {str(getattr(ds, "SeriesInstanceUID", "")) for ds in headers}
    if len(series_uids) != 1:
        return None
    result = []
    for ds in headers:
        try:
            if int(getattr(ds, "NumberOfFrames", 1)) != 1:
                return None
            position = np.asarray(ds.ImagePositionPatient, dtype=float)
            orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
        except (AttributeError, TypeError, ValueError):
            return None
        if (position.shape != (3,) or orientation.shape != (6,)
                or not np.isfinite(position).all() or not np.isfinite(orientation).all()):
            return None
        if normal is None:
            reference_orientation = orientation
            normal = np.cross(orientation[:3], orientation[3:])
            length = np.linalg.norm(normal)
            if not np.isfinite(length) or length < 1e-6:
                return None
            normal /= length
        elif not np.allclose(orientation, reference_orientation, rtol=0, atol=1e-4):
            return None
        result.append((float(np.dot(position, normal)), position))
    return result


def _instance_sort_key(header):
    for name in ("InstanceNumber", "SliceLocation"):
        try:
            value = float(getattr(header, name))
            if np.isfinite(value):
                return value
        except (AttributeError, TypeError, ValueError):
            pass
    return 0.0


def _load_dicom(dicom_dir: Path) -> sitk.Image:
    """
    Read a DICOM series from a directory, returning a SimpleITK image.

    Preserves:
    - Original HU (Hounsfield Unit) values via RescaleSlope/Intercept
    - Full spatial information (origin, spacing, direction)
    - Original bit depth and data range

    Handles common issues:
    - GDCM series detection failures (falls back to pydicom-based sorting)
    - Non-standard file naming (numeric filenames → alphabetical misordering)
    - Nested directory structures
    - Duplicate slice positions in a consistently oriented series

    Args:
        dicom_dir: Path to directory containing DICOM files

    Returns:
        SimpleITK Image

    Raises:
        ValueError: If no valid DICOM series is found
    """
    reader = sitk.ImageSeriesReader()

    # Step 1: Find all directories containing .dcm files
    dcm_containing_dirs = []
    for root, dirs, files in os.walk(str(dicom_dir)):
        if any(f.lower().endswith(".dcm") for f in files):
            dcm_containing_dirs.append(root)

    if not dcm_containing_dirs:
        raise ValueError(f"No DICOM files found in: {dicom_dir}")

    # Step 2: Try GDCM series detection on each directory
    dicom_files = None
    for dcm_dir_path in dcm_containing_dirs:
        try:
            series_ids = reader.GetGDCMSeriesIDs(dcm_dir_path)
            if series_ids:
                best_series = max(series_ids, key=lambda sid: len(
                    reader.GetGDCMSeriesFileNames(dcm_dir_path, sid)
                ))
                candidate_files = reader.GetGDCMSeriesFileNames(dcm_dir_path, best_series)
                if len(candidate_files) > 1:
                    dicom_files = candidate_files
                    logger.debug(f"  GDCM found series with {len(dicom_files)} files")
                    break
        except RuntimeError:
            continue

    # pydicom is optional when GDCM has already selected a series.
    try:
        import pydicom
    except ImportError:
        pydicom = None

    headers = []
    if not dicom_files:
        if pydicom is None:
            raise ImportError(
                "pydicom is required for DICOM reading. "
                "Install with: pip install vesselknit[dicom]"
            )

        logger.debug("  GDCM series detection failed, falling back to pydicom sorting...")
        dicom_files = []
        for dcm_dir_path in dcm_containing_dirs:
            for fname in sorted(os.listdir(dcm_dir_path)):
                if not fname.lower().endswith(".dcm"):
                    continue
                fpath = os.path.join(dcm_dir_path, fname)
                try:
                    ds = pydicom.dcmread(fpath, stop_before_pixels=True)
                except Exception:
                    continue
                dicom_files.append(fpath)
                headers.append(ds)
        if len(dicom_files) < 2:
            raise ValueError(f"Not enough DICOM slices found in: {dicom_dir}")

        positions = _slice_positions(headers)
        if positions is None:
            keys = [_instance_sort_key(ds) for ds in headers]
        else:
            keys = [projection for projection, _ in positions]
        order = sorted(range(len(dicom_files)), key=keys.__getitem__)
        dicom_files = [dicom_files[k] for k in order]
        headers = [headers[k] for k in order]
        logger.debug(f"  pydicom sorted {len(dicom_files)} files")
    elif pydicom is not None:
        try:
            headers = [pydicom.dcmread(path, stop_before_pixels=True) for path in dicom_files]
        except Exception:
            # Retain all files in GDCM order if any header cannot be checked.
            headers = []

    # Drop only coincident origins; equal projections alone can also describe
    # disjoint, in-plane-shifted images. Preserve the reader's order if it
    # is already spatially monotonic.
    positions = _slice_positions(headers) if headers else None
    if positions is not None:
        seen = {}
        unique = []
        unique_projections = []
        for fpath, (projection, position) in zip(dicom_files, positions):
            origins = seen.setdefault(round(projection, 4), [])
            if any(np.allclose(position, p, rtol=0, atol=1e-4) for p in origins):
                continue
            origins.append(position)
            unique.append(fpath)
            unique_projections.append(projection)
        if len(unique) != len(dicom_files):
            logger.info(f"  Deduplicated DICOM slices: {len(dicom_files)} → {len(unique)}")
            # GDCM may fall back to InstanceNumber/filename ordering when
            # duplicate origins are present. Once duplicates are removed,
            # repair a shuffled stack using the same patient-space normal.
            # Preserve valid ascending OR descending reader order. Do not
            # impose an arbitrary order on distinct in-plane shifted images
            # at the same projected position.
            diffs = np.diff(unique_projections)
            if (not (np.all(diffs > 0) or np.all(diffs < 0))
                    and np.all(np.diff(sorted(unique_projections)) > 1e-4)):
                order = sorted(range(len(unique)), key=unique_projections.__getitem__)
                unique = [unique[k] for k in order]
                logger.info("  Reordered deduplicated DICOM slices by spatial position")
            dicom_files = unique
    # Step 5: Read the series with SimpleITK
    reader.SetFileNames(dicom_files)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()

    try:
        image = reader.Execute()
    except RuntimeError as e:
        raise ValueError(f"Failed to read DICOM series from {dicom_dir}: {e}")

    # Keep the geometry from the series reader. Patient Z is not the slice
    # axis in general, and replacing it can move or distort an oblique volume.
    slice_spacing = image.GetSpacing()[2]
    if slice_spacing < 0.3 or slice_spacing > 10.0:
        logger.warning(f"  Unusual DICOM slice spacing: {slice_spacing:.4f}mm (preserved)")
    # Convert to Int16 (standard for HU values)
    if image.GetPixelID() != sitk.sitkInt16:
        image = sitk.Cast(image, sitk.sitkInt16)

    logger.info(
        f"  DICOM loaded: size={image.GetSize()}, "
        f"spacing=[{image.GetSpacing()[0]:.4f}, "
        f"{image.GetSpacing()[1]:.4f}, {image.GetSpacing()[2]:.4f}], "
        f"origin=[{image.GetOrigin()[0]:.2f}, "
        f"{image.GetOrigin()[1]:.2f}, {image.GetOrigin()[2]:.2f}]"
    )

    return image
