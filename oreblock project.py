# oreblock project.py
# 3D block model grade estimator using IDW interpolation
# Ji Lan — Mining Engineering, McGill University
#
# Usage:
#   python oreblock.py                      <- runs on built-in test data
#   python oreblock.py collar.csv assay.csv <- use your own drill holes
#
# collar.csv needs: hole_id, x, y, z, dip, azimuth, total_depth
# assay.csv needs:  hole_id, from_m, to_m, grade

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa


# --- config (set interactively at runtime) ---
BLOCK_SIZE_X = None
BLOCK_SIZE_Y = None
BLOCK_SIZE_Z = None
IDW_POWER = None
IDW_SEARCH_RADIUS = None
MIN_SAMPLES = 3
CUTOFF_GRADE = None
ROCK_DENSITY = None
COMMODITY = None
GRADE_UNITS = "g/t"
OUTPUT_DIR = "."


def ask_float(prompt, default):
    raw = input(f"  {prompt} [{default}]: ").strip()
    return float(raw) if raw else default

def ask_int(prompt, default):
    raw = input(f"  {prompt} [{default}]: ").strip()
    return int(raw) if raw else default

def ask_str(prompt, default):
    raw = input(f"  {prompt} [{default}]: ").strip()
    return raw if raw else default

def get_user_config():
    global BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z
    global IDW_POWER, IDW_SEARCH_RADIUS
    global CUTOFF_GRADE, ROCK_DENSITY, COMMODITY

    print("--- project setup (press Enter to use default) ---\n")

    COMMODITY       = ask_str("commodity (e.g. Au, Cu, Ag)", "Au")
    CUTOFF_GRADE    = ask_float(f"cutoff grade (g/t)", 0.5)
    ROCK_DENSITY    = ask_float("rock density (t/m3)", 2.7)

    print()
    BLOCK_SIZE_X    = ask_float("block size easting  (m)", 10.0)
    BLOCK_SIZE_Y    = ask_float("block size northing (m)", 10.0)
    BLOCK_SIZE_Z    = ask_float("block size elevation (m)", 5.0)

    print()
    IDW_POWER           = ask_int("IDW power (2 = standard)", 2)
    IDW_SEARCH_RADIUS   = ask_float("IDW search radius (m)", 60.0)

    print(f"\n  running with: {COMMODITY}, cutoff={CUTOFF_GRADE} g/t, "
          f"blocks={BLOCK_SIZE_X}x{BLOCK_SIZE_Y}x{BLOCK_SIZE_Z}m, "
          f"density={ROCK_DENSITY} t/m3, IDW power={IDW_POWER}, radius={IDW_SEARCH_RADIUS}m")


# generates fake but realistic drillhole data for testing
def generate_synthetic_data(n_holes=35, seed=42):
    np.random.seed(seed)
    print("generating synthetic drill holes...")

    hole_ids = [f"DH{str(i+1).zfill(3)}" for i in range(n_holes)]
    collar_x = np.random.uniform(20, 180, n_holes)
    collar_y = np.random.uniform(20, 180, n_holes)
    collar_z = np.random.uniform(95, 105, n_holes)
    dips = np.random.uniform(-80, -65, n_holes)
    azimuths = np.random.uniform(0, 360, n_holes)
    depths = np.random.uniform(80, 160, n_holes)

    collars = pd.DataFrame({
        "hole_id": hole_ids,
        "x": collar_x.round(2),
        "y": collar_y.round(2),
        "z": collar_z.round(2),
        "dip": dips.round(1),
        "azimuth": azimuths.round(1),
        "total_depth": depths.round(1)
    })

    # two overlapping grade shells - gives a more realistic looking deposit
    centers = [
        {"xyz": np.array([100, 100, 50]), "peak": 3.2, "decay": 50},
        {"xyz": np.array([120, 90, 40]),  "peak": 2.0, "decay": 35},
    ]

    assay_rows = []
    for _, c in collars.iterrows():
        depth = 0.0
        interval = 5.0
        dip_r = np.radians(c["dip"])
        az_r = np.radians(c["azimuth"])

        while depth < c["total_depth"]:
            depth_to = min(depth + interval, c["total_depth"])
            mid = (depth + depth_to) / 2.0

            # downhole xyz
            dx = mid * np.cos(dip_r) * np.sin(az_r)
            dy = mid * np.cos(dip_r) * np.cos(az_r)
            dz = mid * np.sin(dip_r)

            sx = round(c["x"] + dx, 2)
            sy = round(c["y"] + dy, 2)
            sz = round(c["z"] + dz, 2)

            # grade based on distance from both shells
            mean_grade = 0.0
            pt = np.array([sx, sy, sz])
            for shell in centers:
                dist = np.linalg.norm(pt - shell["xyz"])
                mean_grade += shell["peak"] * np.exp(-dist / shell["decay"])
            mean_grade = max(0.02, mean_grade)

            # lognormal scatter - real assays look like this
            grade = np.random.lognormal(mean=np.log(mean_grade), sigma=0.55)
            grade = round(max(0.0, grade), 3)

            assay_rows.append({
                "hole_id": c["hole_id"],
                "from_m": round(depth, 1),
                "to_m": round(depth_to, 1),
                "grade": grade,
                "sample_x": sx,
                "sample_y": sy,
                "sample_z": sz
            })
            depth = depth_to

    assays = pd.DataFrame(assay_rows)
    collars.to_csv(f"{OUTPUT_DIR}/collar.csv", index=False)
    assays[["hole_id","from_m","to_m","grade"]].to_csv(f"{OUTPUT_DIR}/assay.csv", index=False)
    print(f"  {len(collars)} holes, {len(assays)} intervals — saved collar.csv + assay.csv")
    return collars, assays


def load_data(collar_file, assay_file):
    collars = pd.read_csv(collar_file)
    assays = pd.read_csv(assay_file)

    need_c = {"hole_id","x","y","z","dip","azimuth"}
    need_a = {"hole_id","from_m","to_m","grade"}
    if not need_c.issubset(collars.columns):
        raise ValueError(f"collar missing: {need_c - set(collars.columns)}")
    if not need_a.issubset(assays.columns):
        raise ValueError(f"assay missing: {need_a - set(assays.columns)}")

    print(f"  loaded {len(collars)} holes, {len(assays)} intervals")
    return collars, assays


# converts depth-based assay intervals into xyz+grade points
def composite_to_3d(collars, assays):
    # shortcut if sample coords are already in the assay table
    if "sample_x" in assays.columns:
        pts = assays[["sample_x","sample_y","sample_z","grade"]].copy()
        pts.columns = ["x","y","z","grade"]
        return pts.dropna().reset_index(drop=True)

    rows = []
    lookup = collars.set_index("hole_id")
    for hid, group in assays.groupby("hole_id"):
        if hid not in lookup.index:
            continue
        c = lookup.loc[hid]
        dip_r = np.radians(c["dip"])
        az_r = np.radians(c["azimuth"])
        for _, iv in group.iterrows():
            mid = (iv["from_m"] + iv["to_m"]) / 2.0
            rows.append({
                "x": round(c["x"] + mid * np.cos(dip_r) * np.sin(az_r), 2),
                "y": round(c["y"] + mid * np.cos(dip_r) * np.cos(az_r), 2),
                "z": round(c["z"] + mid * np.sin(dip_r), 2),
                "grade": iv["grade"]
            })
    return pd.DataFrame(rows).dropna().reset_index(drop=True)


def build_block_model(samples):
    pad = max(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z)
    xs = np.arange(samples["x"].min() - pad, samples["x"].max() + pad + BLOCK_SIZE_X, BLOCK_SIZE_X)
    ys = np.arange(samples["y"].min() - pad, samples["y"].max() + pad + BLOCK_SIZE_Y, BLOCK_SIZE_Y)
    zs = np.arange(samples["z"].min() - pad, samples["z"].max() + pad + BLOCK_SIZE_Z, BLOCK_SIZE_Z)

    bx, by, bz = np.meshgrid(xs, ys, zs, indexing="ij")
    blocks = pd.DataFrame({"x": bx.ravel(), "y": by.ravel(), "z": bz.ravel()})
    print(f"  grid: {len(xs)}E x {len(ys)}N x {len(zs)}Z = {len(blocks):,} blocks")
    return blocks


# IDW: weight each nearby sample by 1/distance^p, take weighted average
# blocks with fewer than MIN_SAMPLES neighbours get left as NaN
def idw_interpolate(blocks, samples):
    sc = samples[["x","y","z"]].values.astype(np.float64)
    sg = samples["grade"].values.astype(np.float64)
    bc = blocks[["x","y","z"]].values.astype(np.float64)

    grades = np.full(len(bc), np.nan, dtype=np.float64)
    r2 = IDW_SEARCH_RADIUS ** 2
    n = len(bc)

    print(f"  interpolating {n:,} blocks (power={IDW_POWER}, radius={IDW_SEARCH_RADIUS}m)...")

    for i in range(n):
        if i % 10000 == 0:
            print(f"    {100*i//n}%...", end="\r", flush=True)

        diff = sc - bc[i]
        dist2 = (diff * diff).sum(axis=1)
        mask = dist2 < r2

        if mask.sum() < MIN_SAMPLES:
            continue

        d2 = dist2[mask]
        g = sg[mask]

        if d2.min() == 0:
            grades[i] = g[d2 == 0][0]
        else:
            w = 1.0 / (d2 ** (IDW_POWER / 2.0))
            grades[i] = (w * g).sum() / w.sum()

    print("    done.                    ")
    blocks = blocks.copy()
    blocks["grade"] = grades
    return blocks


def tonnage_grade_curve(blocks, n_cutoffs=50):
    est = blocks.dropna(subset=["grade"])
    block_t = BLOCK_SIZE_X * BLOCK_SIZE_Y * BLOCK_SIZE_Z * ROCK_DENSITY
    cutoffs = np.linspace(0.0, est["grade"].quantile(0.99) * 0.95, n_cutoffs)

    rows = []
    for co in cutoffs:
        above = est[est["grade"] >= co]
        tonnes = len(above) * block_t
        avg = above["grade"].mean() if len(above) > 0 else 0.0
        metal_kg = tonnes * avg / 1000.0
        rows.append({
            "cutoff_gt": round(co, 4),
            "tonnes": round(tonnes, 0),
            "avg_grade": round(avg, 4),
            "metal_kg": round(metal_kg, 1),
            "metal_oz": round(metal_kg / 0.0311, 0)
        })
    return pd.DataFrame(rows)


def print_summary(blocks, tg_curve):
    est = blocks.dropna(subset=["grade"])
    block_t = BLOCK_SIZE_X * BLOCK_SIZE_Y * BLOCK_SIZE_Z * ROCK_DENSITY
    at_co = est[est["grade"] >= CUTOFF_GRADE]
    tonnes = len(at_co) * block_t
    avg = at_co["grade"].mean() if len(at_co) > 0 else 0.0
    metal_oz = tonnes * avg / 1000.0 / 0.0311

    print("\n--- resource summary ---")
    print(f"  blocks estimated   : {len(est):,}")
    print(f"  mean grade         : {est['grade'].mean():.3f} {GRADE_UNITS}")
    print(f"  max grade          : {est['grade'].max():.3f} {GRADE_UNITS}")
    print(f"  unestimated blocks : {blocks['grade'].isna().sum():,}")
    print(f"\n  cutoff: {CUTOFF_GRADE} {GRADE_UNITS}")
    print(f"  tonnes above cutoff: {tonnes:,.0f} t")
    print(f"  average grade      : {avg:.3f} {GRADE_UNITS}")
    print(f"  contained {COMMODITY}       : {metal_oz:,.0f} oz")
    print("------------------------")


def plot_grade_model_3d(blocks):
    est = blocks.dropna(subset=["grade"])
    if len(est) > 10000:
        est = est.sample(10000, random_state=1)

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(
        est["x"], est["y"], est["z"],
        c=est["grade"], cmap="RdYlGn_r",
        s=14, alpha=0.55, linewidths=0,
        vmin=0, vmax=est["grade"].quantile(0.97)
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.45, pad=0.10, aspect=20)
    cbar.set_label(f"{COMMODITY} grade ({GRADE_UNITS})", fontsize=10)

    ax.set_xlabel("Easting (m)", fontsize=9, labelpad=6)
    ax.set_ylabel("Northing (m)", fontsize=9, labelpad=6)
    ax.set_zlabel("Elevation (m)", fontsize=9, labelpad=6)
    ax.set_title(f"3D grade model — {COMMODITY}", fontsize=13, fontweight="bold", pad=14)
    ax.view_init(elev=22, azim=-55)
    plt.tight_layout()

    path = f"{OUTPUT_DIR}/oreblock_grade_model_3d.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path}")


def plot_tonnage_grade(tg_curve):
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()

    c_t = "#1A6FA0"
    c_g = "#D94F3D"

    ax1.fill_between(tg_curve["cutoff_gt"], tg_curve["tonnes"] / 1e3, alpha=0.18, color=c_t)
    ax1.plot(tg_curve["cutoff_gt"], tg_curve["tonnes"] / 1e3, color=c_t, lw=2.5, label="Tonnes (kt)")
    ax2.plot(tg_curve["cutoff_gt"], tg_curve["avg_grade"], color=c_g, lw=2.5, linestyle="--",
             label=f"Avg grade ({GRADE_UNITS})")
    ax1.axvline(x=CUTOFF_GRADE, color="gray", linestyle=":", lw=1.8,
                label=f"cutoff = {CUTOFF_GRADE} {GRADE_UNITS}")

    ax1.set_xlabel(f"Cutoff grade ({GRADE_UNITS})", fontsize=11)
    ax1.set_ylabel("Tonnes (kt)", fontsize=11, color=c_t)
    ax2.set_ylabel(f"Avg grade ({GRADE_UNITS})", fontsize=11, color=c_g)
    ax1.tick_params(axis="y", labelcolor=c_t)
    ax2.tick_params(axis="y", labelcolor=c_g)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)
    fig.suptitle(f"Tonnage-grade curve — {COMMODITY}", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()

    path = f"{OUTPUT_DIR}/oreblock_tonnage_grade.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path}")


def plot_grade_histogram(blocks):
    est = blocks.dropna(subset=["grade"])
    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.hist(est["grade"], bins=60, color="#4C72B0", edgecolor="white", linewidth=0.25, alpha=0.85)
    ax.axvline(CUTOFF_GRADE, color="#D94F3D", lw=2, linestyle="--",
               label=f"cutoff: {CUTOFF_GRADE} {GRADE_UNITS}")
    ax.axvline(est["grade"].mean(), color="#FFA500", lw=2, linestyle="--",
               label=f"mean: {est['grade'].mean():.3f} {GRADE_UNITS}")
    ax.axvline(est["grade"].median(), color="#2CA02C", lw=1.5, linestyle=":",
               label=f"median: {est['grade'].median():.3f} {GRADE_UNITS}")

    ax.set_xlabel(f"Estimated grade ({GRADE_UNITS})", fontsize=11)
    ax.set_ylabel("Block count", fontsize=11)
    ax.set_title(f"Grade distribution — {COMMODITY}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()

    path = f"{OUTPUT_DIR}/oreblock_grade_histogram.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path}")


def plot_plan_view(blocks):
    est = blocks.dropna(subset=["grade"])
    pivot = est.groupby(["x","y"])["grade"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(pivot["x"], pivot["y"], c=pivot["grade"], cmap="hot_r",
                    s=40, alpha=0.85, linewidths=0, vmin=0,
                    vmax=pivot["grade"].quantile(0.97))
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(f"Mean {COMMODITY} grade ({GRADE_UNITS})", fontsize=10)
    ax.set_xlabel("Easting (m)", fontsize=11)
    ax.set_ylabel("Northing (m)", fontsize=11)
    ax.set_title("Plan view — mean grade per column", fontsize=12, fontweight="bold")
    ax.set_aspect("equal")
    plt.tight_layout()

    path = f"{OUTPUT_DIR}/oreblock_plan_view.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path}")


def save_outputs(blocks, tg_curve):
    out = blocks.dropna(subset=["grade"]).copy()
    out["grade"] = out["grade"].round(4)
    out["volume_m3"] = BLOCK_SIZE_X * BLOCK_SIZE_Y * BLOCK_SIZE_Z
    out["tonnes"] = (out["volume_m3"] * ROCK_DENSITY).round(1)

    bm_path = f"{OUTPUT_DIR}/oreblock_block_model.csv"
    out.to_csv(bm_path, index=False)
    print(f"  saved: {bm_path} ({len(out):,} blocks)")

    tg_path = f"{OUTPUT_DIR}/oreblock_tonnage_grade.csv"
    tg_curve.to_csv(tg_path, index=False)
    print(f"  saved: {tg_path}")


def main():
    print("oreblock — 3D block model grade estimator\n")

    # ask for data source
    print("--- data source ---\n")
    use_own = ask_str("use your own CSV files? (y/n)", "n").lower()

    collar_file = None
    assay_file = None
    if use_own == "y":
        collar_file = ask_str("path to collar.csv", "collar.csv")
        assay_file  = ask_str("path to assay.csv",  "assay.csv")

    print()
    get_user_config()
    print()

    print("[1/5] loading drill hole data...")
    if use_own == "y":
        collars, assays = load_data(collar_file, assay_file)
    else:
        collars, assays = generate_synthetic_data()

    print("\n[2/5] compositing to 3D sample points...")
    samples = composite_to_3d(collars, assays)
    print(f"  {len(samples):,} sample points")

    print("\n[3/5] building block model grid...")
    blocks = build_block_model(samples)

    print("\n[4/5] IDW interpolation...")
    blocks = idw_interpolate(blocks, samples)
    print(f"  {blocks['grade'].notna().sum():,} estimated, {blocks['grade'].isna().sum():,} outside radius")

    print("\n[5/5] outputs...")
    tg = tonnage_grade_curve(blocks)
    print_summary(blocks, tg)
    plot_grade_model_3d(blocks)
    plot_tonnage_grade(tg)
    plot_grade_histogram(blocks)
    plot_plan_view(blocks)
    save_outputs(blocks, tg)

    print("\ndone.")


if __name__ == "__main__":
    main()

