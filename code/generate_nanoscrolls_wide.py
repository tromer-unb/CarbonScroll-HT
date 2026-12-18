#!/usr/bin/env python3
"""Generate initial carbon nanoscroll geometries from planar CIFs (angstrom).
Install: python -m pip install numpy ase
Example: python generate_nanoscrolls_wide.py CIFs
Manifest: one row per input CIF, one block of features per scroll configuration.
Assumes first two cell vectors span a planar carbon sheet. Bare edges.
"""
import argparse
import csv
from pathlib import Path
import numpy as np


def arc(theta, radius, pitch):
    """Length along r = radius + k*theta, k = pitch/(2*pi)."""
    k = pitch / (2*np.pi)
    def primitive(r):
        return (r*np.hypot(r, k) + k*k*np.arcsinh(r/k))/(2*k)
    return primitive(radius+k*np.asarray(theta))-primitive(radius)


def inverse_arc(s, radius, pitch, turns):
    """Invert arc length by vectorized bisection (monotonic)."""
    s = np.asarray(s, dtype=float)
    low = np.zeros_like(s)
    high = np.full_like(s, 2*np.pi*turns)
    for _ in range(50):
        mid = (low+high)/2
        below = arc(mid, radius, pitch) < s
        low = np.where(below, mid, low)
        high = np.where(below, high, mid)
    return (low+high)/2


def generate_scroll(atoms, radius, pitch=3.35, turns=2., axis='a', axial_repeat=1,
                    vacuum=15., edge_offset=0., planar_tolerance=0.15):
    from ase import Atoms
    if radius <= 0 or pitch <= 0 or turns <= 0 or axial_repeat < 1 or vacuum <= 0:
        raise ValueError('Radius, pitch, turns, axial repeat and vacuum must be positive.')
    if axis not in ('a', 'b'):
        raise ValueError('axis must be a or b')
    if set(atoms.get_chemical_symbols()) != {'C'}:
        raise ValueError('Expected pure carbon.')
    cell = np.asarray(atoms.cell)
    a, b = cell[[0, 1] if axis == 'a' else [1, 0]]
    axis_length = np.linalg.norm(a)
    e_axis = a / axis_length
    transverse = b - np.dot(b, e_axis)*e_axis
    h = np.linalg.norm(transverse)
    if h < 1e-8:
        raise ValueError('Degenerate in-plane lattice.')
    e_trans = transverse/h
    normal = np.cross(e_axis, e_trans)
    # For a planar sheet, its normal coordinates must be essentially constant.
    normal_fraction = atoms.get_scaled_positions(wrap=False)[:, 2]
    if np.linalg.norm(cell[2]) < 1e-8:
        raise ValueError('Expected a nonzero third cell vector.')
    # Unwrap across the vacuum boundary, if needed.
    center = np.angle(np.mean(np.exp(2j*np.pi*normal_fraction)))/(2*np.pi)
    normal_fraction = center + (normal_fraction-center+0.5)%1-0.5
    positions = atoms.get_positions() + (normal_fraction-atoms.get_scaled_positions(wrap=False)[:, 2])[:, None]*cell[2]
    if np.ptp(positions @ normal) > planar_tolerance:
        raise ValueError('Not planar within tolerance; check CIF orientation.')
    # Use physical projections, which also handle oblique in-plane cells.
    # A strip is periodic along a (or b), and open in the perpendicular direction.
    s0 = (positions @ e_trans - edge_offset) % h
    s0[np.isclose(s0, h, atol=1e-8, rtol=0)] = 0.
    # Track the transverse-cell shifts to retain the axial registry of skew cells.
    shift = np.rint((positions @ e_trans - edge_offset - s0)/h).astype(int)
    z0 = (positions @ e_axis - shift*np.dot(b, e_axis)) % axis_length
    width = float(arc(2*np.pi*turns, radius, pitch))
    repeats = int(np.ceil(width/h))
    s = (s0[None, :] + h*np.arange(repeats)[:, None]).ravel()
    z = (z0[None, :] + np.dot(b, e_axis)*np.arange(repeats)[:, None]).ravel()
    keep = s < width-1e-8
    s, z = s[keep], z[keep] % axis_length
    if len(s) == 0:
        raise ValueError('Empty ribbon.')
    theta = inverse_arc(s, radius, pitch, turns)
    r = radius + pitch*theta/(2*np.pi)
    xyz = np.column_stack((r*np.cos(theta), r*np.sin(theta), z))
    # vacuum is distance between periodic images, not on each side.
    xyz[:, :2] -= xyz[:, :2].min(axis=0)
    spans = xyz[:, :2].max(axis=0)
    xyz[:, :2] += vacuum/2
    result = Atoms('C'*len(s), positions=xyz,
                   cell=[spans[0]+vacuum, spans[1]+vacuum, axis_length],
                   pbc=[False, False, True]).repeat((1, 1, axial_repeat))
    result.wrap()
    result.info.update(radius_A=float(radius), pitch_A=float(pitch), turns=float(turns),
                       axis=axis, strip_width_A=width)
    return result


def main():
    from collections import Counter
    from ase.io import read, write
    from ase.neighborlist import neighbor_list
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, help='CIF file or directory (recursive)')
    p.add_argument('--out', type=Path, default=Path('scrolls'))
    p.add_argument('--radii', nargs='+', type=float, default=[4., 6., 8., 10., 12., 14.])
    p.add_argument('--turns', nargs='+', type=float, default=[2.])
    p.add_argument('--axes', nargs='+', choices=['a','b'], default=['a','b'])
    p.add_argument('--pitch', type=float, default=3.35)
    p.add_argument('--vacuum', type=float, default=15.)
    p.add_argument('--axial-repeat', type=int, default=1)
    p.add_argument('--edge-offset', type=float, default=0.)
    args = p.parse_args()
    if any(not np.isfinite(v) or v <= 0 for v in
           [*args.radii, *args.turns, args.pitch, args.vacuum]) or args.axial_repeat < 1:
        p.error('Radii, turns, pitch, vacuum and axial repeat must be positive and finite.')
    if not np.isfinite(args.edge_offset):
        p.error('Edge offset must be finite.')
    # Remove repeated parameter values, preserving the requested order.
    args.radii = list(dict.fromkeys(args.radii))
    args.axes = list(dict.fromkeys(args.axes))
    args.turns = list(dict.fromkeys(args.turns))
    files = ([args.input] if args.input.is_file() else
             sorted(f for f in args.input.rglob('*')
                    if f.is_file() and f.suffix.lower() == '.cif'))
    if not files:
        p.error('No CIF files found')
    duplicates = [name for name, count in Counter(f.name for f in files).items() if count > 1]
    if duplicates:
        p.error('Duplicate CIF basenames; rename these files to keep the manifest unambiguous: '
                + ', '.join(duplicates))
    args.out.mkdir(parents=True, exist_ok=True)

    # Wide CSV: the first column is the filename only, with .cif extension.
    # Radius and axis are encoded in the feature column names.
    # Multiple turn values, if requested, receive separate N-prefixed blocks.
    features = ['pitch_A', 'turns', 'strip_width_A', 'natoms', 'min_distance_A',
                'undercoordinated_atoms', 'overcoordinated_atoms', 'status']
    configs = []
    for radius in args.radii:
        for axis in args.axes:
            for turns in args.turns:
                prefix = f'R{radius:g}_{axis}'
                if len(args.turns) > 1:
                    prefix += f'_N{turns:g}'
                configs.append((radius, axis, turns, prefix))
    cols = ['CIF'] + [f'{prefix}_{feature}' for _, _, _, prefix in configs
                      for feature in features]
    if len(cols) != len(set(cols)):
        p.error('Parameter values produce duplicate column names.')

    manifest = args.out / 'manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for f in files:
            row = {'CIF': f.name}
            try:
                atoms = read(f, format='cif')
                read_error = None
            except Exception as exc:
                atoms = None
                read_error = f'READ ERROR: {exc}'
            for radius, axis, turns, prefix in configs:
                values = {'pitch_A': args.pitch, 'turns': turns}
                if read_error is not None:
                    values['status'] = read_error
                else:
                    try:
                        scroll = generate_scroll(atoms, radius, args.pitch, turns, axis,
                                                 args.axial_repeat, args.vacuum, args.edge_offset)
                        i, d = neighbor_list('id', scroll, 1.85)
                        coord = np.bincount(i, minlength=len(scroll))
                        minimum = float(d.min()) if len(d) else None
                        values.update(strip_width_A=scroll.info['strip_width_A'],
                                      natoms=len(scroll), min_distance_A=minimum,
                                      undercoordinated_atoms=int(np.sum(coord < 3)),
                                      overcoordinated_atoms=int(np.sum(coord > 3)))
                        status = ('CHECK' if not len(d) or minimum < 1.1 or
                                  np.any(coord > 3) or np.any(coord == 0) else 'INITIAL')
                        rel = f.relative_to(args.input) if args.input.is_dir() else Path(f.name)
                        folder = args.out / rel.parent / rel.stem / f'{axis}_R{radius:g}_N{turns:g}'
                        folder.mkdir(parents=True, exist_ok=True)
                        write(folder / 'scroll.xyz', scroll, format='extxyz')
                        write(folder / 'POSCAR', scroll, format='vasp', direct=True, vasp5=True)
                        values['status'] = status
                    except Exception as exc:
                        values['status'] = f'ERROR: {exc}'
                row.update({f'{prefix}_{key}': value for key, value in values.items()})
                print(f'{f.name} {axis} R={radius:g} N={turns:g}: {values["status"]}', flush=True)
            writer.writerow(row)
            fh.flush()
    print(f'Manifest: {manifest} ({len(files)} CIF rows, {len(configs)} configurations per CIF, {len(cols)} columns)')


if __name__ == '__main__':
    main()
