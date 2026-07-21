# NOTE FOR PEDRO - DAVE et al. (2015), FIGURE 1 REPRODUCTION:
# Dedicated reproduction of all six TE00 dispersion profiles in Figure 1.
# Fixed InGaP height: 250 nm. Widths: 650, 700, 760, 770, 790 and 800 nm.
# Fabrication stack from Dave et al., Opt. Express 23, 4650 (2015):
# air / 250-nm InGaP ridge / 200-nm SiOx / 1-um BCB /
# 3-um thermal SiO2, continued as a SiO2 lower half-space for the eigenmode solve.
# The silicon substrate is intentionally omitted to prevent substrate-localized slab modes.
# Compact but padded vertical MPB domain: y = -2 to +2 um, with the core shifted upward to retain the full SiOx/BCB stack and provide additional cladding decay space.
# Source: https://www.photonics.intec.ugent.be/download/pub_3471.pdf
# The InGaP Ferrini 2002 refractive-index table is loaded externally when present, otherwise from the embedded fallback.
# The spectral sweep is auto-generated from the overlap of the refractive-index
# model limits for the active material stack.
# Square-profile handling: optional physical TE/TM sorting is enabled to reduce
# apparent neff glitches caused by near-degenerate modes swapping order.

#!/usr/bin/env python3
"""
Geometry + frequency sweep for InGaP waveguide
with an end-of-sweep GUI that displays:
- waveguide profile
- |E| intensity colormap
- quiver arrows for in-plane electric-field direction
- controls to browse width / thickness / wavelength / mode

This file is adapted for InGaP nonlinear waveguide sweeps.  The core is
InGaP, the lower half-space/base is SiO2, and the top cladding is swept
between Air and SiO2.

Refractive-index models
-----------------------
The script first looks for external CSV files in the same folder.  If they are
not present, it uses the embedded hardcoded n-model tables in this file.  The
InGaP model included here is `n_InGaP_wvl0p7-24p8_Ferrini2002_EPI61_sellmeier.csv`; only
the real-index section `wl,n` is used by MPB.

Spectral sweep convention
-------------------------
When AUTO_SPECTRAL_SWEEP_FROM_MATERIAL_LIMITS is True, the active frequency
sweep is rebuilt from the common wavelength overlap of the core, substrate,
and non-air top-cladding refractive-index models.  For the InGaP/SiO2 stacks
here, the smallest non-air model range is normally InGaP, so the sweep can be
clipped/generated from approximately 0.7003 um to 24.8 um if auto spectral sweep is enabled.
"""


import csv
import os
import re
import sys
import time
import contextlib
import platform
import socket
import datetime
import shutil
from pathlib import Path

# ============================================================
# RUN REPORT + GLOBAL RUN TIMESTAMP
# ============================================================

REPORT_BEGIN = "# === RUN REPORT BEGIN ==="
REPORT_END = "# === RUN REPORT END ==="

# Timestamp retained for metadata/reporting only.
# It is intentionally NOT included in output filenames or folder names.
RUN_TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
SIMULATION_TARGET = "Dave2015 Fig.1 benchmark"


import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
try:
    from scipy.optimize import linear_sum_assignment
except Exception:
    linear_sum_assignment = None
import matplotlib

# Prefer a simple GUI backend in WSL unless the user explicitly set one.
if os.environ.get("MPLBACKEND", "").strip() == "":
    try:
        matplotlib.use("TkAgg")
    except Exception:
        pass

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox

# Global registry used by the two independent Matplotlib GUI windows.
# Matplotlib TextBox keeps keyboard focus until it is told to stop_typing().
# When two figures are open, clicking a TextBox in the other figure may not
# automatically send a leave/click event to the first figure.  This subclass
# explicitly releases all other TextBoxes before the newly clicked one starts
# capturing keystrokes.
_ACTIVE_GUI_TEXTBOXES = []


class FocusSafeTextBox(TextBox):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _ACTIVE_GUI_TEXTBOXES.append(self)

    def begin_typing(self):
        for textbox in list(_ACTIVE_GUI_TEXTBOXES):
            if textbox is self:
                continue
            try:
                textbox.stop_typing()
            except Exception:
                pass
        super().begin_typing()

from matplotlib.colors import LinearSegmentedColormap
import meep as mp
from meep import mpb
import io

'''Sweeping options'''

SWEEP_WIDTH = True
SWEEP_THICKNESS = False
SWEEP_FREQUENCY = True
SWEEP_WAVELENGTH = False

# Sweep over different material stacks, using MATERIAL_SYSTEMS below.
# If False, the script runs only CORE/SUBSTRATE/TOP_CLADDING below.
SWEEP_MATERIAL_SYSTEM = False

'''Material options'''

# --- Material files ---
# Put CSV files in the same folder as this script if you want to override/use
# external files. If the file is absent, the script will try the embedded
# hardcoded n-model tables near the bottom of this file.
INGAP_FILE = "n_InGaP_Ferrini2002_EPI61_sellmeier.csv"  # legacy alias for InGaP runs
SIO2_FILE = "n_SiO2_Malitson.csv"

# General material file map used by the embedded-index fallback system.
# To change material, usually change CORE_MATERIAL_NAME and, if needed,
# SUBSTRATE_MATERIAL_NAME. The script will select the matching filename here.
MATERIAL_N_MODEL_FILES = {
    "AlGaAs05": "n_AlGaAs05_BATOP_Adachi_300K.csv",
    "AlGaAs_0p5": "n_AlGaAs05_BATOP_Adachi_300K.csv",
    "AlGaAs": "n_AlGaAs_0p26-1p88_Papatryfonos2021.csv",
    "GaP": "n_GaP_0p235-1p7um_Khmelevskaia2021.csv",
    "InGaP": "n_InGaP_wvl0p7-24p8_Ferrini2002_EPI61_sellmeier.csv",
    "LiNbO3-o": "n_LiNbO3-o_0p4-5um_Zelmon1997.csv",
    "LiNbO3_o": "n_LiNbO3-o_0p4-5um_Zelmon1997.csv",
    "SiN": "n_SiNnsto_wvl0p211-1p688_Beliaev_2022.csv",
    "SiNnsto": "n_SiNnsto_wvl0p211-1p688_Beliaev_2022.csv",
    "SiO2": "n_SiO2_wvl0p21-6p7um_Malitson1965.csv",
    "Ta2O5": "n_Ta2O5_wvl0p35-1p80um_Gao2012.csv",
    "TiO2": "n_TiO2_wvl0p300-1p69um-Sarkar2019.csv",
}

# Optional explicit overrides. Leave as None to use MATERIAL_N_MODEL_FILES.
# TOP_CLADDING_N_MODEL_FILE is ignored when TOP_CLADDING_MATERIAL_NAME is Air/Vacuum.
CORE_N_MODEL_FILE = None
SUBSTRATE_N_MODEL_FILE = None
TOP_CLADDING_N_MODEL_FILE = None

CORE_MATERIAL_NAME = "InGaP"
SUBSTRATE_MATERIAL_NAME = "SiO2"
TOP_CLADDING_MATERIAL_NAME = "Air"

# --- Material-system sweep options ---
# InGaP preset: compares air top cladding and SiO2 top cladding, with SiO2 base.
# Compact form: "core-substrate-top". Each entry gets its own rv output folder.
# Example entries: "AlGaAs-SiO2-Air", "AlGaAs-SiO2-SiO2".
RUN_MATERIAL_SYSTEM_SWEEP = SWEEP_MATERIAL_SYSTEM
MATERIAL_SYSTEMS = ["InGaP-SiO2-Air"]
MATERIAL_SYSTEMS_TO_RUN = MATERIAL_SYSTEMS

# True  = one Y/N confirmation before the first material system, then all later
#         material systems run automatically.
# False = ask Y/N separately before each material-system run.
MATERIAL_SYSTEM_SWEEP_SINGLE_CONFIRMATION = True

# Internal flag used by the material-system batch wrapper. Do not edit manually.
_MATERIAL_SYSTEM_BATCH_AUTORUN = False
_CURRENT_MATERIAL_SYSTEM_INDEX = None
_CURRENT_MATERIAL_SYSTEM_TOTAL = None
_MATERIAL_SYSTEM_BATCH_ROOT_DIR = None
_MATERIAL_SYSTEM_GUI_CONTEXTS = []

# If a material-system sweep contains more than one stack, all per-stack output
# folders are placed inside one common parent folder. This keeps the run tidy.


'''Geometry sweep options'''

# --- Geometry sweep settings ---
# GEOMETRY_SWEEP_MODE options:
#   "grid"  -> all combinations of WIDTH_VALUES_NM and THICKNESS_VALUES_NM
#   "pairs" -> only the explicit (thickness_nm, width_nm) pairs in
#              GEOMETRY_THICKNESS_WIDTH_PAIRS_NM
#
# COMSOL-style triplets are interpreted as (start, step, stop), inclusive.
# You can also use explicit lists/tuples, for example: (350, 400, 450).
GEOMETRY_SWEEP_MODE = "pairs"

# v61 InGaP geometry preset requested by Pedro:
# - thicknesses: 350 and 400 nm
# - widths:      250, 350, ..., 1050 nm (same width sweep as v52)
# This keeps the COMSOL-style (start, step, stop) convention used by the script.
# The per-geometry cell, 400 nm margins, and 10 nm physical grid are unchanged.

WIDTH_VALUES_NM = [650, 700, 760, 770, 790, 800]
THICKNESS_VALUES_NM = [250]

# Explicit geometry-pair list used only when GEOMETRY_SWEEP_MODE = "pairs".
# IMPORTANT: pair order is (thickness_nm, width_nm), not (width_nm, thickness_nm).
# This follows the preferred thickness-first notation used for design tables.
# Internally, the solver still receives (width_nm, thickness_nm), and the output
# CSV columns remain width_nm, thickness_nm for compatibility with analysis code.
GEOMETRY_THICKNESS_WIDTH_PAIRS_NM = [
    # Pair order is (thickness_nm, width_nm).
    (250, 650),
    (250, 700),
    (250, 760),
    (250, 770),
    (250, 790),
    (250, 800),
]

# MPB simulation-cell dimensions (computational domain size).
# These define the total size of the simulation box surrounding the waveguide.
# The domain spans:
#   x = [-SX_UM/2, +SX_UM/2]
#   y = [-SY_UM/2, +SY_UM/2]
# The waveguide is placed inside this box together with the surrounding
# air and SiO2 regions. The box should be large enough so the optical
# mode decays before reaching the simulation boundaries.
#
# Auto cell option:
#   New recommended option:
#   When PER_GEOMETRY_SIMULATION_CELL_FROM_CORE_AND_MARGIN = True, the MPB cell is
#   recalculated for EACH simulated geometry, not from the largest geometry in
#   the whole sweep:
#       SX_UM = (current_width_nm     + 2*MARGIN_nm) / 1000
#       SY_UM = (current_thickness_nm + 2*MARGIN_nm) / 1000
#   Example with 400 nm margin:
#       300x200 nm core  -> cell 1.1 x 1.0 um
#       1200x900 nm core -> cell 2.0 x 1.7 um
AUTO_SIMULATION_CELL_FROM_LARGEST_CORE_AND_MARGIN = False  # legacy option; use PER_GEOMETRY_SIMULATION_CELL_FROM_CORE_AND_MARGIN instead
PER_GEOMETRY_SIMULATION_CELL_FROM_CORE_AND_MARGIN = False
SIMULATION_CELL_MARGIN_NM = 700.0

# Manual fallback values used only when AUTO_SIMULATION_CELL_FROM_LARGEST_CORE_AND_MARGIN = False.
MANUAL_SX_UM = 2.8
MANUAL_SY_UM = 3.0

# Exact Dave et al. vertical stack. SiOx is represented by the dispersive SiO2
# model already loaded by v62. BCB is represented by a constant near-telecom
# index. Silicon is intentionally excluded from the eigenmode domain because a
# finite silicon layer creates high-index substrate modes that can be mistaken
# for the InGaP ridge mode.
DAVE2015_EXACT_STACK_ENABLE = True
DAVE2015_SIOX_THICKNESS_UM = 0.200
DAVE2015_BCB_THICKNESS_UM = 1.000
DAVE2015_THERMAL_SIO2_THICKNESS_UM = 3.000
DAVE2015_BCB_INDEX = 1.54
DAVE2015_SILICON_INDEX = 3.48  # schematic/reporting only; not used in the eigenmode geometry

# Active MPB cell size. These are overwritten automatically below if the auto option is enabled.
SX_UM = MANUAL_SX_UM
SY_UM = MANUAL_SY_UM

# ============================================================
# BENT-WAVEGUIDE / MICRORING APPROXIMATION OPTIONS
# ============================================================

# OFF by default: the script behaves exactly like the straight-waveguide solver.
# ON: the cross-section is solved with a conformal bend approximation that imitates
# a waveguide following a circular path, as in a microring resonator.
#
# Important physical scope:
# - This is an effective-index bend approximation, not a full 3D ring simulation.
# - It estimates how curvature changes neff, beta, field profiles, Aeff, and beta2.
# - It does NOT directly calculate radiation/bend loss, Q, coupling to a bus, or
#   discrete resonator linewidths. Those need extra models after this sweep.
BEND_WAVEGUIDE_ENABLE = False

# Ring radius measured from the ring centre to the waveguide centreline.
# Typical microring values can be, for example, 10-500 um depending on platform.
BEND_RADIUS_UM = 100.0

# Number of radial slices used to approximate the bend-transformed refractive index.
# More slices = better bend approximation but slower MPB setup/solve.
BEND_RADIAL_SLICES = 41

# Conformal mapping options:
#   "linear"      -> n_bent(x) = n(x) * (1 + x/R), good first-order approximation
#   "exponential" -> n_bent(x) = n(x) * exp(x/R), common conformal-map form
# Here x is the radial coordinate measured from the waveguide centreline.
BEND_CONFORMAL_MODEL = "linear"

# Safety: avoid non-physical/negative transformed indices if the simulation
# window is too large compared with the bend radius.
BEND_MIN_INDEX_FACTOR = 0.05

# Add microring-derived quantities to the full-map CSV.
# ring_azimuthal_mode_m ≈ beta * R is useful for checking resonance order.
BEND_WRITE_RING_COLUMNS = True

'''Frequency based sweep block'''

# Active frequency-driven sweep.
# Constant frequency spacing is preferred for beta/omega differentiation.
# This InGaP version requests a wavelength span from the first valid InGaP
# model point (~700.305 nm) to 2000 nm. After material models are loaded,
# the helper below rebuilds a uniform 1 THz frequency grid over that span.
AUTO_SPECTRAL_SWEEP_FROM_MATERIAL_LIMITS = False
AUTO_SPECTRAL_SWEEP_POINTS = 391  # compatibility/reporting only; 1 THz grid is used below

# Manual wavelength-span request for this InGaP run.
# Start uses the actual first embedded InGaP model point to avoid extrapolation.
MANUAL_SPECTRAL_SWEEP_FROM_650NM_TO_CORE_MODEL_END = True
# InGaP Ferrini 2002 sweep conditions inherited from v52.
# The requested span is approximately 700.305-2000 nm at a constant 1 THz step.
SPECTRAL_START_WAVELENGTH_UM = 1.250
# Upper limit chosen to cover the wavelength region relevant to the reported
# supercontinuum and long-wavelength dispersive wave without an oversized run.
SPECTRAL_END_WAVELENGTH_UM = 1.950
SPECTRAL_FREQUENCY_STEP_THz = 1.0
# Keep True for physically safe runs: all active material n-models must support
# the requested span. This corrected version CLIPS the requested span to the
# overlap of the available material models instead of crashing. For the embedded
# InGaP + SiO2 tables this means the actual safe sweep becomes approximately
# 700.305 nm to 6.7 um, because InGaP starts above 650 nm and SiO2 ends at 6.7 um.
SPECTRAL_REQUIRE_ALL_MATERIALS_VALID = True
SPECTRAL_CLIP_REQUEST_TO_AVAILABLE_MODEL_OVERLAP = True

# Fallback values used only before the material models are loaded.
# These are overwritten in run_single_material_system() when the manual
# spectral span is configured.
FREQ_START_THz = 149.896229000000  # 2000 nm longest wavelength edge
FREQ_STOP_THz  = 428.088405369799  # 700.305017 nm shortest wavelength edge
FREQ_STEP_THz  = SPECTRAL_FREQUENCY_STEP_THz

frequencies_THz = np.arange(
    FREQ_START_THz,
    FREQ_STOP_THz + 0.5 * FREQ_STEP_THz,
    FREQ_STEP_THz
)
wavelengths_um = 299.792458 / frequencies_THz

# Optional compatibility variables.
WAVELENGTH_START_UM = float(wavelengths_um[0])
WAVELENGTH_STOP_UM  = float(wavelengths_um[-1])
WAVELENGTH_STEP_UM  = abs(float(np.mean(np.diff(wavelengths_um))))

'''Wavelength based sweep block'''

# Wavelength arrays are derived from the active frequency sweep above.
# The material-range clipping routine below preserves the frequency-driven grid.

'''Mode options'''

NUM_MODES = 2
# Solve extra raw MPB bands, then keep only the physically selected TE00/TM00-like outputs.
# This protects the run against unrelated higher-order/cladding bands appearing first.
NUM_SOLVER_BANDS = 3
MODE_TYPE_RATIO_THRESHOLD = 10.0


# ============================================================
# OUTPUT NAMING OPTIONS
# ============================================================

# Output filenames and the main run folder are now generated from the
# ACTUAL sweep settings below: material stack, geometry list, spectral range,
# number of modes, and resolution. This avoids stale output names when the
# script filename or an old manual surname is not updated.
#
# Recommended default: keep AUTO_OUTPUT_NAMING_FROM_CURRENT_SETTINGS = True.
AUTO_OUTPUT_NAMING_FROM_CURRENT_SETTINGS = True

# Optional free-text tag appended to output names. Keep empty unless you want
# to add a human note such as "test", "resume", or "higherres".
# This tag is appended after the auto-generated sweep label, so it cannot
# replace or hide the actual sweep parameters.
USER_OUTPUT_TAG = "Dave2015_Fig1_noSilicon_coreMasksFixed_6rawBands_widths650_700_760_770_790_800"

# Legacy/manual surname support. This is ignored while
# AUTO_OUTPUT_NAMING_FROM_CURRENT_SETTINGS = True. Use only if you deliberately
# want fully manual filenames.
CUSTOM_SWEEP_SURNAME = ""

'''Simulation resolution / physical grid option'''
# MPB spatial resolution is expressed in pixels per micron.
# This version uses a physically meaningful grid-spacing control instead:
#
#     GRID_SPACING_NM = 20.0  ->  one MPB pixel is about 10 nm x 10 nm
#     RESOLUTION      = ceil(1000 / GRID_SPACING_NM) pixels/um
#
# The simulation cell can still adapt to each geometry through
# PER_GEOMETRY_SIMULATION_CELL_FROM_CORE_AND_MARGIN, but the physical grid pitch
# stays constant across the whole sweep. This is preferred for comparing neff,
# beta1, and beta2 between different geometries.
USE_PHYSICAL_GRID_SPACING = True
GRID_SPACING_NM = 10.0

# Manual fallback resolution used only when USE_PHYSICAL_GRID_SPACING = False.
BASE_RESOLUTION = 24

if USE_PHYSICAL_GRID_SPACING:
    RESOLUTION = int(np.ceil(1000.0 / float(GRID_SPACING_NM)))
else:
    RESOLUTION = int(BASE_RESOLUTION)

ACTUAL_GRID_SPACING_NM = 1000.0 / float(RESOLUTION)

# Legacy variables retained only so older print/report code does not break.
# They are disabled in this physical-grid version.
ADAPTIVE_RESOLUTION_FROM_LARGEST_CORE_PIXELS = False
ADAPTIVE_RESOLUTION_ROUND_TO_INTEGER = True
ADAPTIVE_RESOLUTION_MIN = None
ADAPTIVE_RESOLUTION_MAX = None

# ============================================================
# PRE-RUN MESH / SIMULATION-CELL PREVIEW OPTIONS
# ============================================================

# When True, a Matplotlib window opens before the Y/N launch prompt.
# It shows the real simulation-cell dimensions, waveguide rectangle,
# substrate/top-cladding split, and the MPB grid pitch implied by RESOLUTION.
# Close the preview window to return to the terminal confirmation prompt.
# Disabled because the legacy two-layer preview does not depict the added
# SiOx/BCB/thermal-oxide/silicon stack. The saved 1550-nm field/epsilon images
# produced after the run do show the actual multilayer solver geometry.
PREVIEW_MESH_BEFORE_CONFIRMATION = True

# Choose which geometries to preview before the run. Options:
#   "first"             -> only the first geometry in the sweep
#   "first_middle_last" -> up to 3 representative geometries
#   "all"               -> every geometry, useful only for small sweeps
MESH_PREVIEW_GEOMETRIES = "first_middle_last"

# Draw explicit grid lines only when the preview is not too dense.
# For dense grids, the preview writes the grid pitch and shows a light raster
# instead of thousands of lines.
MESH_PREVIEW_MAX_GRID_LINES = 140

# Save the preview figure inside the output folder after the user confirms.
# This is useful for remembering exactly what mesh/profile was inspected.
SAVE_MESH_PREVIEW_AFTER_CONFIRMATION = True

# When True, the MPB coordinate origin is placed at the waveguide-core centre.
# The core is positioned around CORE_CENTER_Y_UM.  For this padded Dave2015
# benchmark the core is shifted upward so the complete SiOx + BCB stack fits
# inside the y = [-1, +1] um domain.
CENTER_WAVEGUIDE_CORE_IN_CELL = True

# Compact Dave2015 vertical cell: y = [-1, +1] um.
# The core is shifted upward so the complete 200-nm SiOx and 1-um BCB
# layers remain inside the reduced cell.  This leaves approximately
# 0.475 um of air above the core and 0.075 um of SiO2 below the BCB.
CORE_CENTER_Y_UM = 0.400


def core_y_bounds_um(thickness_um):
    """Return (core_bottom_y, core_top_y) in MPB coordinates."""
    thickness_um = float(thickness_um)
    if globals().get("CENTER_WAVEGUIDE_CORE_IN_CELL", True):
        core_center_y = float(globals().get("CORE_CENTER_Y_UM", 0.0))
        return core_center_y - 0.5 * thickness_um, core_center_y + 0.5 * thickness_um
    return 0.0, thickness_um


def substrate_block_geometry_um(thickness_um):
    """Return (height_um, centre_y_um) for the substrate block.

    The substrate is the region below the core bottom. The rest of the cell uses
    the top-cladding default material, and the core block overrides both.
    """
    y_min = -0.5 * float(SY_UM)
    core_bottom, _ = core_y_bounds_um(thickness_um)
    substrate_height = max(0.0, core_bottom - y_min)
    substrate_center = y_min + 0.5 * substrate_height
    return substrate_height, substrate_center


def substrate_preview_bounds_um(thickness_um):
    """Return (y_min, core_bottom_y, core_top_y, y_max) for plotting."""
    y_min = -0.5 * float(SY_UM)
    y_max = 0.5 * float(SY_UM)
    core_bottom, core_top = core_y_bounds_um(thickness_um)
    return y_min, core_bottom, core_top, y_max

'''Guided/leaky mode diagnostics'''

# Modes are not rejected when they are below the cladding/substrate light line.
# Instead, the CSV and GUI report whether each solved band is guided or leaky-like.
# This lets the user see where a branch becomes leaky without forcing it to NaN.
GUIDED_NEFF_MARGIN = 0.0
GUIDED_REFERENCE_CLADDING = "max_top_and_substrate"  # uses max(n_top=1, n_sub)

# ============================================================
# LEAKY / BELOW-LIGHT-LINE POINT DISPLAY OPTIONS
# ============================================================

# Keep strict guided-only filtering for quantitative beta2/octave-span analysis.
# This protects numerical differentiation from below-light-line / leaky-like
# branches, which can produce misleading beta1 and beta2 values.
BETA2_ANALYSIS_USE_GUIDED_POINTS_ONLY = True

# For visual inspection in the interactive numerical-results viewer, continue
# beta1/beta2 curves through finite leaky/below-light-line points instead of
# abruptly stopping at the guided cutoff.  The y-axis label/status text warns
# when this relaxed viewer display is being used.
DISPERSION_VIEWER_SHOW_LEAKY_POINTS = True

# For the saved raw neff/beta/beta1/beta2 geometry plots, show finite leaky
# points as well.  This does not affect the beta2 CSV or octave-span summary.
SAVED_DISPERSION_PLOTS_SHOW_LEAKY_POINTS = True

'''Mode sorting options'''

# Output mode ordering used in the CSV and GUI.
# Square waveguides often make the first two bands nearly degenerate.  If modes
# are sorted only by neff, tiny numerical changes can swap their order and look
# like a glitch in neff.  Keeping PHYSICAL_MODE_SORTING=True makes mode 1 favour
# the Ex/TE-like branch and mode 2 favour the Ey/TM-like branch when possible.
# Set to False if you deliberately want pure eigenvalue order by descending neff.
PHYSICAL_MODE_SORTING = True

# Stronger branch tracking across wavelength points.
# This follows each mode by the electric-field overlap with the same mode at
# the previous wavelength, instead of relying only on neff order or TE/TM score.
# It is especially useful near crossings / avoided crossings where two bands
# exchange neff order and the neff curve would otherwise jump.
OVERLAP_MODE_TRACKING = True
# Full-force overlap tracking options.
# - A normalized vectorial field overlap is computed from Ex/Ey/Ez over the full MPB grid.
# - Neighboring wavelength points are matched with a one-to-one global assignment
#   across all requested modes, instead of greedy mode-by-mode matching.
# - This is still local in wavelength, but it is the robust practical mode-tracking
#   method for these 2-mode/low-mode dispersion sweeps.
MODE_OVERLAP_TRACK_MIN_SCORE = 1e-6
MODE_OVERLAP_TRACK_ASSIGNMENT = "hungarian"  # "hungarian" or "exhaustive" fallback
MODE_OVERLAP_TRACK_ALWAYS_USE_OVERLAP_IF_AVAILABLE = True
MODE_OVERLAP_TRACK_PRINT_LOW_SCORE_WARNINGS = False

# ============================================================
# ELECTRIC-FIELD PROFILE EXPORT OPTIONS
# ============================================================

# Save static field-viewer-like PNG images from the MPB electric-field profiles.
# Images are written inside:
#   plots_and_field_profiles_by_geometry/thickness_XXXnm/width_YYYnm/<FIELD_PROFILE_FOLDER_NAME>/
SAVE_FIELD_PROFILES = True

# Modes to save. Use "all" to save every simulated mode, or a list such as [1] or [1, 2].
# Mode numbers follow the CSV convention: mode 1 = highest neff, mode 2 = second-highest neff.
FIELD_PROFILE_MODES_TO_SAVE = [1]

# Select which wavelengths/frequencies are exported for each geometry. Options:
#   "first_middle_last"       -> first, middle and last simulated wavelength
#   "middle"                  -> only the middle simulated wavelength
#   "uniform_wavelength"      -> FIELD_PROFILE_N_POINTS points equally spaced in wavelength
#   "uniform_frequency"       -> FIELD_PROFILE_N_POINTS points equally spaced in frequency
#   "specific_wavelengths_um" -> closest simulated points to FIELD_PROFILE_WAVELENGTHS_UM
#   "specific_frequencies_THz"-> closest simulated points to FIELD_PROFILE_FREQUENCIES_THz
FIELD_PROFILE_SELECTION_MODE = "specific_wavelengths_um"
FIELD_PROFILE_N_POINTS = 3
FIELD_PROFILE_WAVELENGTHS_UM = [1.55]
FIELD_PROFILE_FREQUENCIES_THz = [193.414]

# Backward-compatible alias used by older parts of the script.
SAVE_FIELD_PROFILES_AT_MIN_BETA2 = SAVE_FIELD_PROFILES
FIELD_PROFILE_FOLDER_NAME = "field_profiles"

# ============================================================
# POLARIZATION-FLIPPING ANALYSIS OPTIONS
# ============================================================

# Enable the compact TE/TM crossing / polarization-flipping summary CSV.
# When True, the script writes one extra CSV with the short result type
# "polar_flip". This file summarizes the mode-1/mode-2 closest-neff point
# for each geometry and includes Δneff, Δβ, L_pi, and full beat length.
RUN_POLAR_FLIP_ANALYSIS = False
POLAR_FLIP_MODE_A = 1
POLAR_FLIP_MODE_B = 2

# Naming note:
#   True  -> output file uses the short typed prefix: <stack>_polar_flip_...
#   False -> no polar_flip CSV is created. The full-map CSV is still saved.
POLAR_FLIP_OUTPUT_TAG = "polar_flip"

# ============================================================
# DISPERSION / BETA2 ANALYSIS OPTIONS
# ============================================================

# Enable the standard post-sweep dispersion analysis.
# When True, the script keeps the original beta2/octave-span workflow:
#   - beta2 CSV
#   - octave-span summary CSV
#   - structured beta/beta1/beta2 plots by thickness/width
#   - optional field-profile image folders controlled by SAVE_FIELD_PROFILES above
#
# This is intentionally independent from RUN_POLAR_FLIP_ANALYSIS, so one run can do:
#   dispersion only, polarization flipping only, both, or neither.
RUN_DISPERSION_BETA2_ANALYSIS = True
MAKE_DISPERSION_BETA2_PLOTS = True
DISPERSION_BETA2_MODE_INDEX = [1]
# Use "all" to post-process every mode from 1..NUM_MODES, or use a list such as [1, 2], or a single integer.

'''Simulation time estimation'''

# Runtime estimate settings.
# The script prints a rough estimate before asking whether to start the sweep.
# Calibrate this number after one or two real runs on the same machine.
# Example: if a completed run took 7200 s for 900 solves at RESOLUTION=24,
# set ESTIMATE_SECONDS_PER_SOLVE_AT_RES24 = 7200/900 = 8.0.
# Current calibration from latest completed RESOLUTION=24 run on HP-Z2/Linux:
# 3003 solves completed in 1543.2272 s, so 1543.2272/3003 = 0.514 s/solve.
# Keep this value conservative enough for the sweep itself; post-processing/GUI opening
# can add a small extra overhead after the MPB solve loop finishes.
ESTIMATE_SECONDS_PER_SOLVE_AT_RES24 = 0.514
ESTIMATE_RESOLUTION_SCALING_POWER = 2.0
ESTIMATE_UNCERTAINTY_FACTOR_LOW = 0.5
ESTIMATE_UNCERTAINTY_FACTOR_HIGH = 2.0

''''''


def expand_comsol_style_values(values, label="values"):
    """
    Expand a COMSOL-style sweep definition into a numpy array.

    Accepted forms:
    - (start, step, stop): inclusive sweep, like COMSOL range(start, step, stop)
    - [v1, v2, v3, ...] or (v1, v2, v3, ...): explicit values

    Note: A 3-number tuple/list is treated as (start, step, stop). If you want
    exactly three explicit values that are not a range, use a non-uniform list
    or set GEOMETRY_SWEEP_MODE="pairs".
    """
    if isinstance(values, np.ndarray):
        values = values.tolist()

    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple, got {type(values).__name__}: {values!r}")

    if len(values) == 0:
        raise ValueError(f"{label} cannot be empty")

    vals = [float(v) for v in values]

    if len(vals) == 3:
        start, step, stop = vals
        if abs(step) <= 1e-12:
            if abs(stop - start) <= 1e-12:
                return np.array([start], dtype=float)
            raise ValueError(f"{label} has zero step but start != stop: {values!r}")

        if (stop - start) * step < -1e-12:
            raise ValueError(f"{label} step sign does not move from start to stop: {values!r}")

        n = int(np.floor((stop - start) / step + 1e-9)) + 1
        arr = start + step * np.arange(n, dtype=float)

        # Include stop if floating point arithmetic ended just below it.
        if len(arr) == 0 or abs(arr[-1] - stop) > max(1e-9, abs(step) * 1e-9):
            candidate = arr[-1] + step if len(arr) else start
            if (step > 0 and candidate <= stop + abs(step) * 1e-9) or (step < 0 and candidate >= stop - abs(step) * 1e-9):
                arr = np.append(arr, candidate)

        arr = arr[(arr <= stop + abs(step) * 1e-9)] if step > 0 else arr[(arr >= stop - abs(step) * 1e-9)]
        return np.array(arr, dtype=float)

    return np.array(vals, dtype=float)


def format_geometry_value_nm(x):
    x = float(x)
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:g}".replace(".", "p")


def geometry_values_label(values):
    if isinstance(values, np.ndarray):
        values = values.tolist()
    if isinstance(values, (list, tuple)) and len(values) == 3:
        return f"{format_geometry_value_nm(values[0])}-{format_geometry_value_nm(values[1])}-{format_geometry_value_nm(values[2])}"
    expanded = expand_comsol_style_values(values)
    if len(expanded) <= 5:
        return "_".join(format_geometry_value_nm(v) for v in expanded)
    return f"list{len(expanded)}_{format_geometry_value_nm(expanded[0])}_to_{format_geometry_value_nm(expanded[-1])}"


def geometry_pairs_thickness_width_label():
    """
    Compact filename label for explicit geometry pairs.

    Example:
        pairs2_thi400-450_wid500-800

    where:
        pairs2  -> 2 explicit geometry pairs
        thi     -> thickness span [nm]
        wid     -> width span [nm]
    """
    pairs_tw = geometry_pairs_as_thickness_width()

    thicknesses = [float(t) for t, _ in pairs_tw]
    widths = [float(w) for _, w in pairs_tw]

    thi_min = format_geometry_value_nm(min(thicknesses))
    thi_max = format_geometry_value_nm(max(thicknesses))

    wid_min = format_geometry_value_nm(min(widths))
    wid_max = format_geometry_value_nm(max(widths))

    return (
        f"pairs{len(pairs_tw)}_"
        f"thi{thi_min}-{thi_max}_"
        f"wid{wid_min}-{wid_max}"
    )


def spectral_values_label():
    """
    Compact spectral filename label.

    Rules:
    - The actively swept variable is named first.
    - The equivalent converted range is placed in parentheses.

    Examples:
        frq416-0p25-422THz(wvl710-720nm)
        wvl710-0p25-720nm(frq416-422THz)
    """
    spectral_tag = get_active_spectral_tag()

    wl_nm = 1000.0 * np.array(wavelengths_um, dtype=float)
    wl_min = format_geometry_value_nm(np.min(wl_nm))
    wl_max = format_geometry_value_nm(np.max(wl_nm))

    frq_vals = np.array(frequencies_THz, dtype=float)
    frq_min = format_name_number(np.min(frq_vals), 3)
    frq_max = format_name_number(np.max(frq_vals), 3)

    if spectral_tag == "frq":
        frq_start = format_name_number(FREQ_START_THz, 3)
        frq_step = format_name_number(FREQ_STEP_THz, 3)
        frq_stop = format_name_number(FREQ_STOP_THz, 3)

        return (
            f"frq{frq_start}-{frq_step}-{frq_stop}THz"
            f"(wvl{wl_min}-{wl_max}nm)"
        )

    if spectral_tag == "wvl":
        wvl_start = format_geometry_value_nm(1000.0 * WAVELENGTH_START_UM)
        wvl_step = format_geometry_value_nm(1000.0 * abs(WAVELENGTH_STEP_UM))
        wvl_stop = format_geometry_value_nm(1000.0 * WAVELENGTH_STOP_UM)

        return (
            f"wvl{wvl_start}-{wvl_step}-{wvl_stop}nm"
            f"(frq{frq_min}-{frq_max}THz)"
        )

    raise ValueError(f"Unsupported spectral tag: {spectral_tag}")


def normalize_thickness_width_geometry_pairs(pairs):
    """
    Validate explicit geometry pairs written as (thickness_nm, width_nm).

    The returned list is converted to the internal solver convention:
        (width_nm, thickness_nm)

    This keeps the user-facing geometry list thickness-first while preserving
    the existing output CSV convention: width_nm, thickness_nm.
    """
    if not isinstance(pairs, (list, tuple)):
        raise TypeError(
            "GEOMETRY_THICKNESS_WIDTH_PAIRS_NM must be a list/tuple of "
            "(thickness_nm, width_nm) pairs"
        )

    out = []
    for i, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(
                f"Geometry pair #{i + 1} must be (thickness_nm, width_nm), got {pair!r}"
            )

        thickness_nm, width_nm = float(pair[0]), float(pair[1])

        if thickness_nm <= 0 or width_nm <= 0:
            raise ValueError(
                f"Geometry pair #{i + 1} must be positive "
                f"(thickness_nm, width_nm), got {pair!r}"
            )

        # Internal convention used throughout the solver: (width_nm, thickness_nm).
        candidate = (width_nm, thickness_nm)
        # Avoid duplicate geometry pairs. Duplicate pairs create duplicate wavelength/omega
        # rows in the CSV; numerical differentiation beta -> beta1 -> beta2 then sees
        # zero spacing and produces inf/NaN. Preserve the first occurrence only.
        if not any(np.isclose(candidate[0], old_w) and np.isclose(candidate[1], old_t) for old_w, old_t in out):
            out.append(candidate)

    if len(out) == 0:
        raise ValueError(
            "GEOMETRY_THICKNESS_WIDTH_PAIRS_NM cannot be empty "
            "when GEOMETRY_SWEEP_MODE='pairs'"
        )

    return out


def geometry_pairs_as_thickness_width():
    """
    Return the active geometry list in user-facing order:
        (thickness_nm, width_nm)
    """
    return [(float(t), float(w)) for w, t in build_geometry_list_nm()]


def build_geometry_list_nm():
    mode = str(GEOMETRY_SWEEP_MODE).strip().lower()

    if mode == "grid":
        widths = expand_comsol_style_values(WIDTH_VALUES_NM, label="WIDTH_VALUES_NM")
        thicknesses = expand_comsol_style_values(THICKNESS_VALUES_NM, label="THICKNESS_VALUES_NM")

        if np.any(widths <= 0) or np.any(thicknesses <= 0):
            raise ValueError("All width and thickness values must be positive")

        return [(float(w), float(t)) for w in widths for t in thicknesses]

    if mode == "pairs":
        return normalize_thickness_width_geometry_pairs(GEOMETRY_THICKNESS_WIDTH_PAIRS_NM)

    raise ValueError("GEOMETRY_SWEEP_MODE must be either 'grid' or 'pairs'")


def get_geometry_sweep_summary():
    geometries = build_geometry_list_nm()
    widths = np.array([g[0] for g in geometries], dtype=float)
    thicknesses = np.array([g[1] for g in geometries], dtype=float)
    return {
        "mode": str(GEOMETRY_SWEEP_MODE).strip().lower(),
        "geometries": geometries,
        "n_geometries": len(geometries),
        "widths_unique": np.unique(widths),
        "thicknesses_unique": np.unique(thicknesses),
        "width_min": float(np.min(widths)),
        "width_max": float(np.max(widths)),
        "thickness_min": float(np.min(thicknesses)),
        "thickness_max": float(np.max(thicknesses)),
    }


def configure_simulation_cell_from_largest_core_margin():
    """Set SX_UM and SY_UM from the largest active waveguide geometry.

    This guarantees a fixed air/substrate/top-cladding margin around the biggest
    core in each direction. Smaller geometries automatically have larger margins.

    For a core-centered cell, the largest core has:
        left/right margin = (SX_UM - max_width_um) / 2
        top/bottom margin = (SY_UM - max_thickness_um) / 2
    """
    global SX_UM, SY_UM

    if not bool(globals().get("AUTO_SIMULATION_CELL_FROM_LARGEST_CORE_AND_MARGIN", False)):
        SX_UM = float(globals().get("MANUAL_SX_UM", SX_UM))
        SY_UM = float(globals().get("MANUAL_SY_UM", SY_UM))
        return {
            "auto": False,
            "SX_UM": SX_UM,
            "SY_UM": SY_UM,
        }

    margin_nm = float(globals().get("SIMULATION_CELL_MARGIN_NM", 400.0))
    if margin_nm < 0:
        raise ValueError("SIMULATION_CELL_MARGIN_NM must be non-negative.")

    geom_summary = get_geometry_sweep_summary()
    max_width_nm = float(geom_summary["width_max"])
    max_thickness_nm = float(geom_summary["thickness_max"])

    SX_UM = (max_width_nm + 2.0 * margin_nm) / 1000.0
    SY_UM = (max_thickness_nm + 2.0 * margin_nm) / 1000.0

    return {
        "auto": True,
        "margin_nm": margin_nm,
        "max_width_nm": max_width_nm,
        "max_thickness_nm": max_thickness_nm,
        "SX_UM": SX_UM,
        "SY_UM": SY_UM,
    }



def simulation_cell_for_geometry_margin(width_nm, thickness_nm):
    """Return the simulation-cell size for one geometry.

    If PER_GEOMETRY_SIMULATION_CELL_FROM_CORE_AND_MARGIN is enabled, the cell is
    adapted independently for each width/thickness pair so the core has exactly
    SIMULATION_CELL_MARGIN_NM on the left, right, top and bottom. Otherwise the
    current global/manual cell is used.
    """
    if bool(globals().get("PER_GEOMETRY_SIMULATION_CELL_FROM_CORE_AND_MARGIN", False)):
        margin_nm = float(globals().get("SIMULATION_CELL_MARGIN_NM", 400.0))
        if margin_nm < 0:
            raise ValueError("SIMULATION_CELL_MARGIN_NM must be non-negative.")
        sx = (float(width_nm) + 2.0 * margin_nm) / 1000.0
        sy = (float(thickness_nm) + 2.0 * margin_nm) / 1000.0
        return float(sx), float(sy)
    return float(SX_UM), float(SY_UM)


def set_active_simulation_cell_for_geometry(width_nm, thickness_nm):
    """Update global SX_UM/SY_UM before building an MPB solver for one geometry."""
    global SX_UM, SY_UM
    sx, sy = simulation_cell_for_geometry_margin(width_nm, thickness_nm)
    SX_UM = float(sx)
    SY_UM = float(sy)
    return SX_UM, SY_UM


def adaptive_resolution_for_geometry(width_nm, thickness_nm):
    """Return the MPB resolution for one geometry.

    In v60 this is no longer geometry-adaptive. Instead, when
    USE_PHYSICAL_GRID_SPACING is enabled, all geometries use the same physical
    grid pitch:

        ACTUAL_GRID_SPACING_NM = 1000 / RESOLUTION

    For GRID_SPACING_NM = 10 nm, RESOLUTION = 100 pixels/um for every geometry.
    The cell size still adapts per geometry, so the number of pixels in the
    computational window changes naturally with the core size + margins.
    """
    if bool(globals().get("USE_PHYSICAL_GRID_SPACING", True)):
        requested_nm = float(globals().get("GRID_SPACING_NM", 10.0))
        if requested_nm <= 0:
            raise ValueError("GRID_SPACING_NM must be positive.")
        return int(np.ceil(1000.0 / requested_nm))

    return int(globals().get("BASE_RESOLUTION", globals().get("RESOLUTION", 24)))

def set_active_resolution_for_geometry(width_nm, thickness_nm):
    """Update the global MPB RESOLUTION before solving one geometry."""
    global RESOLUTION
    RESOLUTION = adaptive_resolution_for_geometry(width_nm, thickness_nm)
    return RESOLUTION


def set_active_cell_and_resolution_for_geometry(width_nm, thickness_nm):
    """Update SX_UM/SY_UM and RESOLUTION for one geometry."""
    sx, sy = set_active_simulation_cell_for_geometry(width_nm, thickness_nm)
    res = set_active_resolution_for_geometry(width_nm, thickness_nm)
    return sx, sy, res

def format_name_number(x, decimals=6):
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    s = f"{x:.{decimals}f}".rstrip("0").rstrip(".")
    return s.replace(".", "_")


def is_real_sweep(start, stop, step, tol=1e-12):
    """
    Return True if a variable is actually being swept.
    """
    if abs(stop - start) <= tol:
        return False

    if abs(step) <= tol:
        raise ValueError(
            f"Invalid sweep definition: start={start}, stop={stop}, step={step}. "
            f"Step cannot be zero when start != stop."
        )

    return True


def validate_boolean_sweep_flag(flag_name, flag_value):
    """
    Ensure a sweep flag is boolean.
    """
    if not isinstance(flag_value, bool):
        raise TypeError(
            f"{flag_name} must be True or False, got {type(flag_value).__name__}: {flag_value!r}"
        )


def validate_declared_vs_actual_sweep(flag_name, flag_value, actual_is_sweep, start, step, stop):
    """
    Compare declared flag with actual sweep.
    """
    if flag_value != actual_is_sweep:
        raise ValueError(
            f"{flag_name}={flag_value} does not match actual sweep "
            f"(start={start}, step={step}, stop={stop})"
        )


def sweep_validation():
    """
    Master validation function.
    Call this once before running anything important.
    """

    # --- 1) Check flags are booleans ---
    validate_boolean_sweep_flag("SWEEP_WIDTH", SWEEP_WIDTH)
    validate_boolean_sweep_flag("SWEEP_THICKNESS", SWEEP_THICKNESS)
    validate_boolean_sweep_flag("SWEEP_FREQUENCY", SWEEP_FREQUENCY)
    validate_boolean_sweep_flag("SWEEP_WAVELENGTH", SWEEP_WAVELENGTH)
    validate_boolean_sweep_flag("SWEEP_MATERIAL_SYSTEM", SWEEP_MATERIAL_SYSTEM)

    # --- 2) Check geometry sweep definition ---
    # Width/thickness boolean flags are kept for backward-compatible reporting,
    # but the actual geometry list is now defined by GEOMETRY_SWEEP_MODE.
    build_geometry_list_nm()

    # --- 3) Check spectral logic ---
    if SWEEP_FREQUENCY and SWEEP_WAVELENGTH:
        raise ValueError("Choose only one: frequency OR wavelength sweep")

    if (not SWEEP_FREQUENCY) and (not SWEEP_WAVELENGTH):
        raise ValueError("You must enable one spectral sweep")

    # --- 4) Validate active spectral sweep ---
    if SWEEP_FREQUENCY:
        actual_freq = is_real_sweep(FREQ_START_THz, FREQ_STOP_THz, FREQ_STEP_THz)
        if not actual_freq:
            raise ValueError("Frequency flag is True but no real frequency sweep detected")

    if SWEEP_WAVELENGTH:
        actual_wvl = is_real_sweep(
            WAVELENGTH_START_UM,
            WAVELENGTH_STOP_UM,
            abs(WAVELENGTH_STEP_UM)
        )
        if not actual_wvl:
            raise ValueError("Wavelength flag is True but no real wavelength sweep detected")


def get_sweep_spec():
    spec = []
    geom_summary = get_geometry_sweep_summary()

    if geom_summary["mode"] == "grid":
        spec.append({
            "tag": "geom",
            "mode": "grid",
            "n_geometries": geom_summary["n_geometries"],
            "width_values": WIDTH_VALUES_NM,
            "thickness_values": THICKNESS_VALUES_NM,
        })
    elif geom_summary["mode"] == "pairs":
        spec.append({
            "tag": "geom",
            "mode": "pairs_thickness_width_input",
            "n_geometries": geom_summary["n_geometries"],
        })

    if SWEEP_FREQUENCY:
        spec.append({"tag": "frq", "start": FREQ_START_THz, "step": FREQ_STEP_THz, "stop": FREQ_STOP_THz})

    if SWEEP_WAVELENGTH:
        spec.append({
            "tag": "wvl",
            "start": WAVELENGTH_START_UM * 1000,
            "step": abs(WAVELENGTH_STEP_UM * 1000),
            "stop": WAVELENGTH_STOP_UM * 1000,
        })

    spec.append({"tag": "mod", "value": NUM_MODES})

    return spec

def get_active_spectral_tag():
    if SWEEP_FREQUENCY and not SWEEP_WAVELENGTH:
        return "frq"
    if SWEEP_WAVELENGTH and not SWEEP_FREQUENCY:
        return "wvl"
    raise ValueError("Exactly one of SWEEP_FREQUENCY or SWEEP_WAVELENGTH must be True.")


def get_active_spectral_values():
    """
    Return the active spectral sweep values and metadata.
    """
    tag = get_active_spectral_tag()

    if tag == "frq":
        return {
            "tag": "frq",
            "values": np.array(frequencies_THz, dtype=float),
            "unit": "THz",
        }

    if tag == "wvl":
        return {
            "tag": "wvl",
            "values": np.array(wavelengths_um, dtype=float),
            "unit": "um",
        }

    raise ValueError(f"Unsupported spectral tag: {tag}")



def configure_active_spectral_sweep_from_material_limits(wl_core, wl_sub, wl_top=None):
    """
    Rebuild the active frequency sweep from the common wavelength overlap of the
    active material n-models.

    This is the safest way to use the smallest refractive-index model as the
    basis for the spectral sweep.  The grid stays uniformly spaced in frequency,
    which is preferred for beta/omega differentiation and beta2 extraction.
    """
    global frequencies_THz, wavelengths_um
    global FREQ_START_THz, FREQ_STOP_THz, FREQ_STEP_THz
    global WAVELENGTH_START_UM, WAVELENGTH_STOP_UM, WAVELENGTH_STEP_UM

    if not AUTO_SPECTRAL_SWEEP_FROM_MATERIAL_LIMITS:
        return None

    ranges = [np.array(wl_core, dtype=float), np.array(wl_sub, dtype=float)]
    if wl_top is not None:
        ranges.append(np.array(wl_top, dtype=float))

    wl_min_allowed = max(float(np.min(wl)) for wl in ranges)
    wl_max_allowed = min(float(np.max(wl)) for wl in ranges)
    if wl_min_allowed >= wl_max_allowed:
        raise ValueError(
            f"No overlapping wavelength range for automatic spectral sweep: "
            f"[{wl_min_allowed:.9f}, {wl_max_allowed:.9f}] um"
        )

    n_points = int(AUTO_SPECTRAL_SWEEP_POINTS)
    if n_points < 3:
        raise ValueError("AUTO_SPECTRAL_SWEEP_POINTS must be at least 3 for dispersion processing.")

    f_start = 299.792458 / wl_max_allowed  # longest wavelength = lowest frequency
    f_stop = 299.792458 / wl_min_allowed   # shortest wavelength = highest frequency
    frequencies_THz = np.linspace(f_start, f_stop, n_points, dtype=float)
    wavelengths_um = 299.792458 / frequencies_THz

    FREQ_START_THz = float(frequencies_THz[0])
    FREQ_STOP_THz = float(frequencies_THz[-1])
    FREQ_STEP_THz = float(np.mean(np.diff(frequencies_THz))) if len(frequencies_THz) > 1 else 0.0
    WAVELENGTH_START_UM = float(wavelengths_um[0])
    WAVELENGTH_STOP_UM = float(wavelengths_um[-1])
    WAVELENGTH_STEP_UM = float(abs(np.mean(np.diff(wavelengths_um)))) if len(wavelengths_um) > 1 else 0.0

    return {
        "wl_min_allowed": wl_min_allowed,
        "wl_max_allowed": wl_max_allowed,
        "n_points": n_points,
        "freq_start_THz": FREQ_START_THz,
        "freq_stop_THz": FREQ_STOP_THz,
        "freq_step_THz": FREQ_STEP_THz,
    }


def configure_active_spectral_sweep_from_manual_wavelength_request(wl_core, wl_sub, wl_top=None):
    """
    Rebuild the active frequency sweep from the explicit wavelength request:
        SPECTRAL_START_WAVELENGTH_UM -> SPECTRAL_END_WAVELENGTH_UM

    For this Figure 1 preset, SPECTRAL_START_WAVELENGTH_UM = 1.250 um and
    SPECTRAL_END_WAVELENGTH_UM = 1.950 um. The plotted paper-comparison window
    is 1.350-1.875 um; the extra spectral padding stabilizes differentiation.

    The grid remains uniformly spaced in frequency at SPECTRAL_FREQUENCY_STEP_THz,
    which is preferred for beta/omega differentiation and beta2 extraction.
    """
    global frequencies_THz, wavelengths_um
    global FREQ_START_THz, FREQ_STOP_THz, FREQ_STEP_THz
    global WAVELENGTH_START_UM, WAVELENGTH_STOP_UM, WAVELENGTH_STEP_UM

    if not MANUAL_SPECTRAL_SWEEP_FROM_650NM_TO_CORE_MODEL_END:
        return None

    wl_core = np.array(wl_core, dtype=float)
    wl_sub = np.array(wl_sub, dtype=float)
    material_ranges = [(CORE_MATERIAL_NAME, wl_core), (SUBSTRATE_MATERIAL_NAME, wl_sub)]
    if wl_top is not None:
        material_ranges.append((TOP_CLADDING_MATERIAL_NAME, np.array(wl_top, dtype=float)))

    requested_wl_min = float(SPECTRAL_START_WAVELENGTH_UM)
    requested_wl_max = float(np.max(wl_core) if SPECTRAL_END_WAVELENGTH_UM is None else SPECTRAL_END_WAVELENGTH_UM)

    if requested_wl_min <= 0 or requested_wl_max <= 0 or requested_wl_min >= requested_wl_max:
        raise ValueError(
            f"Invalid manual spectral wavelength request: "
            f"start={requested_wl_min:.9f} um, end={requested_wl_max:.9f} um"
        )

    # Safe model-overlap handling.  The user-facing request is 650 nm to the
    # InGaP/core model end, but MPB material interpolation must not extrapolate.
    # Therefore, when SPECTRAL_CLIP_REQUEST_TO_AVAILABLE_MODEL_OVERLAP=True, the
    # actual sweep is clipped to the common wavelength range supported by all
    # active n-models.  With the embedded tables this is normally:
    #   max(650 nm, InGaP min ≈ 700.305 nm, SiO2 min = 210 nm) -> ~700.305 nm
    #   min(InGaP max = 24.8 um, SiO2 max = 6.7 um)            -> 6.7 um
    model_wl_min_allowed = max(float(np.min(wl)) for _, wl in material_ranges)
    model_wl_max_allowed = min(float(np.max(wl)) for _, wl in material_ranges)

    actual_wl_min = requested_wl_min
    actual_wl_max = requested_wl_max

    if SPECTRAL_REQUIRE_ALL_MATERIALS_VALID:
        if globals().get("SPECTRAL_CLIP_REQUEST_TO_AVAILABLE_MODEL_OVERLAP", False):
            clipped_min = max(requested_wl_min, model_wl_min_allowed)
            clipped_max = min(requested_wl_max, model_wl_max_allowed)
            if clipped_min >= clipped_max:
                raise ValueError(
                    "Manual spectral sweep request has no overlap with the available refractive-index data.\n"
                    f"Requested [{requested_wl_min:.9f}, {requested_wl_max:.9f}] um; "
                    f"available common overlap [{model_wl_min_allowed:.9f}, {model_wl_max_allowed:.9f}] um."
                )
            if abs(clipped_min - requested_wl_min) > 1e-9 or abs(clipped_max - requested_wl_max) > 1e-9:
                print(
                    "\n⚠️  Requested wavelength span was clipped to the valid material-model overlap.\n"
                    f"Requested : {requested_wl_min:.9f} to {requested_wl_max:.9f} um\n"
                    f"Actual    : {clipped_min:.9f} to {clipped_max:.9f} um\n"
                    "Reason    : at least one active refractive-index model does not cover the full requested span.\n"
                )
            actual_wl_min = clipped_min
            actual_wl_max = clipped_max
        else:
            unsupported = []
            for label, wl in material_ranges:
                wl_min = float(np.min(wl))
                wl_max = float(np.max(wl))
                if requested_wl_min < wl_min - 1e-9 or requested_wl_max > wl_max + 1e-9:
                    unsupported.append(
                        f"{label} model range [{wl_min:.9f}, {wl_max:.9f}] um "
                        f"does not cover requested [{requested_wl_min:.9f}, {requested_wl_max:.9f}] um"
                    )
            if unsupported:
                raise ValueError(
                    "Manual spectral sweep request is outside the available refractive-index data.\n"
                    + "\n".join("- " + msg for msg in unsupported)
                    + "\nUse/replace CSV n-models that cover the requested wavelength range, "
                    + "or set SPECTRAL_CLIP_REQUEST_TO_AVAILABLE_MODEL_OVERLAP=True to run only the safe overlap."
                )

    # Frequency sweep must run from longest wavelength to shortest wavelength.
    # Use a true constant 1 THz grid for cleaner beta/omega differentiation.
    f_start = 299.792458 / actual_wl_max
    f_stop_requested = 299.792458 / actual_wl_min
    step_thz = float(globals().get("SPECTRAL_FREQUENCY_STEP_THz", 1.0))
    if step_thz <= 0:
        raise ValueError("SPECTRAL_FREQUENCY_STEP_THz must be positive.")

    frequencies_THz = np.arange(
        f_start,
        f_stop_requested + 0.5 * step_thz,
        step_thz,
        dtype=float,
    )
    # Do not allow the last point to go past the shortest valid wavelength.
    frequencies_THz = frequencies_THz[frequencies_THz <= f_stop_requested + 1e-9]
    if len(frequencies_THz) < 3:
        raise ValueError("Need at least 3 frequency points for dispersion processing.")

    wavelengths_um = 299.792458 / frequencies_THz

    FREQ_START_THz = float(frequencies_THz[0])
    FREQ_STOP_THz = float(frequencies_THz[-1])
    FREQ_STEP_THz = float(step_thz)
    n_points = int(len(frequencies_THz))
    WAVELENGTH_START_UM = float(wavelengths_um[0])
    WAVELENGTH_STOP_UM = float(wavelengths_um[-1])
    WAVELENGTH_STEP_UM = float(abs(np.mean(np.diff(wavelengths_um)))) if len(wavelengths_um) > 1 else 0.0

    return {
        "requested_wl_min_um": requested_wl_min,
        "requested_wl_max_um": requested_wl_max,
        "actual_wl_min_um": actual_wl_min,
        "actual_wl_max_um": actual_wl_max,
        "material_common_wl_min_um": model_wl_min_allowed,
        "material_common_wl_max_um": model_wl_max_allowed,
        "n_points": n_points,
        "freq_start_THz": FREQ_START_THz,
        "freq_stop_THz": FREQ_STOP_THz,
        "freq_step_THz": FREQ_STEP_THz,
    }

def restrict_active_spectral_sweep_to_material_range(wl_core, wl_sub, wl_top=None):
    """
    Clip the active spectral sweep to the wavelength overlap supported by
    both the core and substrate index tables. Updates the global sweep arrays
    so filenames, sweep summaries, and loops all use the valid range.
    """
    global frequencies_THz, wavelengths_um
    global FREQ_START_THz, FREQ_STOP_THz, WAVELENGTH_START_UM, WAVELENGTH_STOP_UM, WAVELENGTH_STEP_UM

    material_ranges = []
    wl_core = np.array(wl_core, dtype=float)
    wl_sub = np.array(wl_sub, dtype=float)
    material_ranges.append(("core", wl_core))
    material_ranges.append(("substrate", wl_sub))
    if wl_top is not None:
        wl_top = np.array(wl_top, dtype=float)
        material_ranges.append(("top", wl_top))

    wl_min_allowed = max(float(np.min(wl)) for _, wl in material_ranges)
    wl_max_allowed = min(float(np.max(wl)) for _, wl in material_ranges)

    if wl_min_allowed >= wl_max_allowed:
        ranges_txt = "; ".join(
            f"{label} range=[{float(np.min(wl)):.9f}, {float(np.max(wl)):.9f}] um"
            for label, wl in material_ranges
        )
        raise ValueError(
            f"No overlapping wavelength range between materials. {ranges_txt}"
        )

    current_wavelengths = np.array(wavelengths_um, dtype=float)
    mask = (current_wavelengths >= wl_min_allowed) & (current_wavelengths <= wl_max_allowed)

    if not np.any(mask):
        raise ValueError(
            f"Current sweep does not overlap the material tables. "
            f"Requested wavelengths span [{float(np.min(current_wavelengths)):.9f}, {float(np.max(current_wavelengths)):.9f}] um, "
            f"but valid overlap is [{wl_min_allowed:.9f}, {wl_max_allowed:.9f}] um"
        )

    frequencies_THz = np.array(frequencies_THz, dtype=float)[mask]
    wavelengths_um = 299.792458 / frequencies_THz

    if len(frequencies_THz) < 2:
        raise ValueError("Need at least 2 valid spectral points after clipping to material range.")

    FREQ_START_THz = float(frequencies_THz[0])
    FREQ_STOP_THz = float(frequencies_THz[-1])
    WAVELENGTH_START_UM = float(wavelengths_um[0])
    WAVELENGTH_STOP_UM = float(wavelengths_um[-1])
    WAVELENGTH_STEP_UM = float(abs(np.mean(np.diff(wavelengths_um))))

    return {
        "wl_min_allowed": wl_min_allowed,
        "wl_max_allowed": wl_max_allowed,
        "n_points": int(len(wavelengths_um)),
        "sweep_wl_min": float(np.min(wavelengths_um)),
        "sweep_wl_max": float(np.max(wavelengths_um)),
    }


def tag_to_pretty_name(tag):
    mapping = {
        "wid": "Width",
        "thi": "Thickness",
        "geom": "Geometry",
        "frq": "Frequency",
        "wvl": "Wavelength",
        "mod": "Modes",
    }
    return mapping.get(tag, tag)


def tag_to_unit(tag):
    mapping = {
        "wid": "nm",
        "thi": "nm",
        "geom": "",
        "frq": "THz",
        "wvl": "nm",
        "mod": "",
    }
    return mapping.get(tag, "")


def safe_material_name_for_filename(name):
    """Return a compact material name suitable for output filenames."""
    return str(name).replace(" ", "")


def stack_name_for_filename():
    """
    Full stack label used at the beginning of output filenames.

    It always includes:
        core-base_cladding-top_cladding

    Examples:
        SiN-SiO2-SiO2
        SiN-SiO2-Air
    """
    core_name = safe_material_name_for_filename(CORE_MATERIAL_NAME)
    base_name = safe_material_name_for_filename(SUBSTRATE_MATERIAL_NAME)
    top_name = safe_material_name_for_filename(TOP_CLADDING_MATERIAL_NAME)
    return f"{core_name}-{base_name}-{top_name}"




def material_stack_title():
    """Return the active material waveguide system for figure titles.

    This intentionally mirrors the stack label used in output filenames, so
    every saved/interactive graph title identifies the simulated waveguide
    system, for example: SiN-SiO2-Air or SiN-SiO2-SiO2.
    """
    return stack_name_for_filename()


def electric_field_profile_title():
    """Standard title for electric-field profile figures/windows."""
    return (
        f"{material_stack_title()} | Electrical field profile\n"
        f"{CORE_MATERIAL_NAME} (core) - "
        f"{SUBSTRATE_MATERIAL_NAME} (base clad) - "
        f"{TOP_CLADDING_MATERIAL_NAME} (top clad)"
    )


def run_source_label_for_filename():
    """
    Short source-code label used at the beginning of output filenames.

    Example:
        script: v18t_SiN_SiO2_SiO2_full_stack_names_gui_fixed.py
        label : rv18t

    The leading "r" means "run".
    """
    try:
        script_stem = Path(__file__).stem
    except NameError:
        script_stem = Path(sys.argv[0]).stem if len(sys.argv) > 0 else "interactive"

    version_token = script_stem.split("_")[0] if script_stem else "unknown"
    return f"r{version_token}"




def sanitize_output_component(text, max_len=180):
    """Make a readable folder/file component safe for common filesystems."""
    text = str(text).strip()
    bad_chars = '<>:\"/\\|?*'
    for ch in bad_chars:
        text = text.replace(ch, '_')
    text = text.replace(' ', '_')
    while '__' in text:
        text = text.replace('__', '_')
    text = text.strip('._-')
    if not text:
        text = 'results'
    return text[:int(max_len)]


def output_run_label_for_filename():
    """
    Compact run label derived from the actual sweep settings.

    This label deliberately does NOT use the Python filename. The filename is
    only recorded in the run report for provenance.
    """
    if not AUTO_OUTPUT_NAMING_FROM_CURRENT_SETTINGS:
        manual = str(CUSTOM_SWEEP_SURNAME).strip()
        if manual:
            return sanitize_output_component(manual, max_len=220)

    # Keep filenames deliberately short.  The full sweep configuration,
    # USER_OUTPUT_TAG, smoothing settings and source script are preserved in
    # the run-report header inside the CSV; repeating all of them here can
    # exceed the common 255-character filename limit on Linux/WSL.
    def compact_range(values):
        values = np.asarray(values, dtype=float)
        lo = format_name_number(float(np.nanmin(values)), 1)
        hi = format_name_number(float(np.nanmax(values)), 1)
        return lo if np.isclose(float(np.nanmin(values)), float(np.nanmax(values))) else f"{lo}-{hi}"

    geom_summary = get_geometry_sweep_summary()
    geom_kind = "grid" if geom_summary["mode"] == "grid" else f"pairs{int(geom_summary['n_geometries'])}"
    w_label = compact_range(geom_summary["widths_unique"])
    t_label = compact_range(geom_summary["thicknesses_unique"])

    active_wavelength_nm = 1000.0 * np.asarray(wavelengths_um, dtype=float)
    wl_label = compact_range(active_wavelength_nm)

    parts = [geom_kind, f"t{t_label}", f"w{w_label}", f"wl{wl_label}", f"m{NUM_MODES}", f"r{RESOLUTION}"]
    if BEND_WAVEGUIDE_ENABLE:
        parts.append("bend")
    return sanitize_output_component("_".join(parts), max_len=100)


# RV prefix controls must be defined before OUTPUT_FILE is built.
# They are repeated in the user-control section only if already defined.
USE_RV_PREFIX_FOR_OUTPUT_FILES = globals().get("USE_RV_PREFIX_FOR_OUTPUT_FILES", True)
USE_RV_PREFIX_FOR_OUTPUT_FOLDERS = globals().get("USE_RV_PREFIX_FOR_OUTPUT_FOLDERS", True)

def typed_output_prefix(result_type):
    """
    Standard typed output prefix derived from the actual material stack.

    Examples:
        InGaP-SiO2-Air_full-neff
        InGaP-SiO2-Air_beta2
        InGaP-SiO2-Air_polar_flip
        InGaP-SiO2-Air_oct-span
    """
    prefix = run_source_label_for_filename() if USE_RV_PREFIX_FOR_OUTPUT_FILES else ""
    parts = [p for p in [prefix, stack_name_for_filename(), result_type] if str(p).strip()]
    return "_".join(parts)


def build_output_filename():
    """Primary results table using the short human-readable family naming standard."""
    return f"{typed_output_prefix('full-map')}.csv"


CELL_AUTOSIZE_REPORT = configure_simulation_cell_from_largest_core_margin()  # legacy/manual initial cell; per-geometry cell is set inside each solve
sweep_validation()
OUTPUT_FILE = build_output_filename()


def get_input_simulation_file_name():
    """Return the name of the simulation script shown in final Matplotlib windows."""
    try:
        return Path(__file__).name
    except NameError:
        return Path(sys.argv[0]).name if len(sys.argv) > 0 else "interactive_session"



def build_postprocess_geometry_base():
    """Very short geometry label shared by post-processing result files."""
    geom_summary = get_geometry_sweep_summary()
    widths = np.asarray(geom_summary["widths_unique"], dtype=float).ravel()
    thicknesses = np.asarray(geom_summary["thicknesses_unique"], dtype=float).ravel()

    def one_or_range(values):
        lo = float(np.nanmin(values))
        hi = float(np.nanmax(values))
        lo_s = format_name_number(lo, 1)
        hi_s = format_name_number(hi, 1)
        return lo_s if np.isclose(lo, hi) else f"{lo_s}-{hi_s}"

    return f"t{one_or_range(thicknesses)}_w{one_or_range(widths)}"


def build_beta2_output_filename():
    """
    Standard beta2 CSV filename.

    Example:
        rv24t_SiN-SiO2-SiO2_beta2_pairs1_thi300-300_wid400-400_mod3_res24_B2-smo3l30xw31p3.csv
    """
    return f"{typed_output_prefix('beta2')}.csv"


def build_oct_span_output_filename():
    """
    Standard octave-span CSV filename.

    Example:
        rv24t_SiN-SiO2-SiO2_oct-span_pairs1_thi300-300_wid400-400_mod3_res24_B2-smo3l30xw31p3_oct-span.csv
    """
    return f"{typed_output_prefix('oct-span')}.csv"



def build_neff_comparison_filename(mode_a=1, mode_b=2):
    base = Path(OUTPUT_FILE).stem

    # Convert main full-neff output stem into a typed polar_flip output stem.
    full_prefix = typed_output_prefix("full-neff")
    cross_prefix = typed_output_prefix(POLAR_FLIP_OUTPUT_TAG)

    if base.startswith(full_prefix):
        base = cross_prefix + base[len(full_prefix):]
    else:
        # Fallback: keep geometry/spectral information but still force typed prefix.
        parts = base.split("_")
        base = "_".join([cross_prefix] + parts[1:])

    return (
        f"{base}_"
        f"{POLAR_FLIP_OUTPUT_TAG}_mod{mode_a}-{mode_b}_"
        f"doubledfreq.csv"
    )


def interpolate_at_target(x_vals, y_vals, x_target):
    x_vals = np.array(x_vals, dtype=float)
    y_vals = np.array(y_vals, dtype=float)
    mask = np.isfinite(x_vals) & np.isfinite(y_vals)
    x_vals = x_vals[mask]
    y_vals = y_vals[mask]

    if len(x_vals) < 2:
        return np.nan

    order = np.argsort(x_vals)
    x_vals = x_vals[order]
    y_vals = y_vals[order]

    if x_target < x_vals[0] or x_target > x_vals[-1]:
        return np.nan

    return float(np.interp(x_target, x_vals, y_vals))


def signed_delta_beta_rad_per_m(neff_a, neff_b, lambda_um):
    """Return signed Δβ = β_a - β_b in rad/m.

    β = 2π n_eff / λ, with λ in metres.
    This is the central phase-mismatch quantity for TE/TM beating,
    polarization oscillation, and polarization-flipping design maps.
    """
    if not (np.isfinite(neff_a) and np.isfinite(neff_b) and np.isfinite(lambda_um)):
        return np.nan
    lambda_m = float(lambda_um) * 1e-6
    if lambda_m <= 0:
        return np.nan
    return float(2.0 * np.pi * (float(neff_a) - float(neff_b)) / lambda_m)


def polarization_length_metrics_from_delta_beta(delta_beta_rad_per_m):
    """Return useful polarization-beating length metrics from Δβ.

    L_pi  = π / |Δβ|  : half-beat / polarization-flip length scale.
    L_2pi = 2π / |Δβ| : full beat length.
    Both are returned in metres, microns, and millimetres.
    """
    if not np.isfinite(delta_beta_rad_per_m):
        L_pi_m = np.nan
        L_2pi_m = np.nan
    else:
        abs_delta_beta = abs(float(delta_beta_rad_per_m))
        if abs_delta_beta == 0.0:
            L_pi_m = np.inf
            L_2pi_m = np.inf
        else:
            L_pi_m = float(np.pi / abs_delta_beta)
            L_2pi_m = float(2.0 * np.pi / abs_delta_beta)

    return {
        "abs_delta_beta_rad_per_m": abs(float(delta_beta_rad_per_m)) if np.isfinite(delta_beta_rad_per_m) else np.nan,
        "L_pi_m": L_pi_m,
        "L_pi_um": L_pi_m * 1e6 if np.isfinite(L_pi_m) else L_pi_m,
        "L_pi_mm": L_pi_m * 1e3 if np.isfinite(L_pi_m) else L_pi_m,
        "L_2pi_m": L_2pi_m,
        "L_2pi_um": L_2pi_m * 1e6 if np.isfinite(L_2pi_m) else L_2pi_m,
        "L_2pi_mm": L_2pi_m * 1e3 if np.isfinite(L_2pi_m) else L_2pi_m,
    }


def polar_flip_csv_header(mode_a=1, mode_b=2):
    return [
        "width_nm",
        "thickness_nm",
        f"min_abs_delta_neff_mode{mode_a}and{mode_b}",
        f"signed_delta_neff_mode{mode_a}minus{mode_b}",
        f"signed_delta_beta_mode{mode_a}minus{mode_b}_rad_per_m",
        f"abs_delta_beta_mode{mode_a}and{mode_b}_rad_per_m",
        "polar_flip_L_pi_m",
        "polar_flip_L_pi_um",
        "polar_flip_L_pi_mm",
        "polar_beat_L_2pi_m",
        "polar_beat_L_2pi_um",
        "polar_beat_L_2pi_mm",
        "lambda_cross_um",
        "lambda_cross_nm",
        "freq_cross_THz",
        f"neff_mode_{mode_a}_at_cross",
        f"neff_mode_{mode_b}_at_cross",
        f"beta_mode_{mode_a}_at_cross_rad_per_m",
        f"beta_mode_{mode_b}_at_cross_rad_per_m",
        "lambda_2f_nm",
        f"neff_mode_{mode_a}_at_lambda_2f",
        f"neff_mode_{mode_b}_at_lambda_2f",
        "valid_spectral_points_used",
    ]


def init_neff_polar_flip_csv(out_path, mode_a=1, mode_b=2, report_lines=None):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        if report_lines is not None:
            write_report_header(f, report_lines)

        writer = csv.writer(f)
        writer.writerow(polar_flip_csv_header(mode_a=mode_a, mode_b=mode_b))
        f.flush()
        os.fsync(f.fileno())


def build_neff_polar_flip_row_for_geometry(
    width_nm,
    thickness_nm,
    lambdas,
    freqs,
    neff_a,
    neff_b,
):
    lambdas = np.array(lambdas, dtype=float)
    freqs = np.array(freqs, dtype=float)
    neff_a = np.array(neff_a, dtype=float)
    neff_b = np.array(neff_b, dtype=float)

    valid = np.isfinite(lambdas) & np.isfinite(freqs) & np.isfinite(neff_a) & np.isfinite(neff_b)
    if not np.any(valid):
        return None

    lambdas = lambdas[valid]
    freqs = freqs[valid]
    neff_a = neff_a[valid]
    neff_b = neff_b[valid]

    delta = np.abs(neff_a - neff_b)
    idx = int(np.argmin(delta))

    lambda_cross_um = float(lambdas[idx])
    lambda_cross_nm = 1000.0 * lambda_cross_um
    freq_cross_thz = float(freqs[idx])
    lambda_2f_nm = 1000.0 * lambda_cross_um / 2.0
    lambda_2f_um = lambda_cross_um / 2.0

    neff_a_cross = float(neff_a[idx])
    neff_b_cross = float(neff_b[idx])
    signed_delta_neff = float(neff_a_cross - neff_b_cross)
    signed_delta_beta = signed_delta_beta_rad_per_m(neff_a_cross, neff_b_cross, lambda_cross_um)
    length_metrics = polarization_length_metrics_from_delta_beta(signed_delta_beta)

    beta_a_cross = neff_to_beta_rad_per_m(neff_a_cross, lambda_cross_um)
    beta_b_cross = neff_to_beta_rad_per_m(neff_b_cross, lambda_cross_um)

    neff_a_at_2f = interpolate_at_target(lambdas, neff_a, lambda_2f_um)
    neff_b_at_2f = interpolate_at_target(lambdas, neff_b, lambda_2f_um)

    return [
        int(round(width_nm)),
        int(round(thickness_nm)),
        float(delta[idx]),
        signed_delta_neff,
        signed_delta_beta,
        length_metrics["abs_delta_beta_rad_per_m"],
        length_metrics["L_pi_m"],
        length_metrics["L_pi_um"],
        length_metrics["L_pi_mm"],
        length_metrics["L_2pi_m"],
        length_metrics["L_2pi_um"],
        length_metrics["L_2pi_mm"],
        lambda_cross_um,
        lambda_cross_nm,
        freq_cross_thz,
        neff_a_cross,
        neff_b_cross,
        beta_a_cross,
        beta_b_cross,
        lambda_2f_nm,
        neff_a_at_2f,
        neff_b_at_2f,
        int(len(lambdas)),
    ]


def append_neff_polar_flip_row(out_path, row):
    if row is None:
        return
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())

def generate_polar_flip_summary_csv(results_path, mode_a=1, mode_b=2):
    """Regenerate the compact polar_flip summary CSV from a full-neff sweep CSV.

    This is useful if you already ran the expensive MPB sweep and later want to
    rebuild the crossing / Δβ / polarization-length summary without rerunning MPB.
    """
    results = load_csv(results_path)

    geometry_pairs = sorted(set(
        (float(w), float(t))
        for w, t in zip(np.array(results["width_nm"], dtype=float), np.array(results["thickness_nm"], dtype=float))
        if np.isfinite(w) and np.isfinite(t)
    ))

    neff_a_col = f"neff_mode_{mode_a}"
    neff_b_col = f"neff_mode_{mode_b}"

    out_name = build_neff_comparison_filename(mode_a=mode_a, mode_b=mode_b)
    out_path = results_path.parent / out_name

    rows_out = []

    for width_nm, thickness_nm in geometry_pairs:
        mask = (
            np.isclose(np.array(results["width_nm"], dtype=float), width_nm) &
            np.isclose(np.array(results["thickness_nm"], dtype=float), thickness_nm)
        )
        subset = results[mask]

        if len(subset) == 0:
            continue

        row = build_neff_polar_flip_row_for_geometry(
            width_nm=width_nm,
            thickness_nm=thickness_nm,
            lambdas=np.array(subset["wavelength_um"], dtype=float),
            freqs=np.array(subset["frequency_THz"], dtype=float),
            neff_a=np.array(subset[neff_a_col], dtype=float),
            neff_b=np.array(subset[neff_b_col], dtype=float),
        )
        if row is not None:
            rows_out.append(row)

    rows_out.sort(key=lambda r: (r[0], r[1]))

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(polar_flip_csv_header(mode_a=mode_a, mode_b=mode_b))
        writer.writerows(rows_out)

    return out_path


def generate_neff_crossing_summary_csv(results_path, mode_a=1, mode_b=2):
    """Backward-compatible alias for older notebooks/scripts.

    The file it creates is now a polar_flip CSV, not only a neff-crossing CSV.
    """
    return generate_polar_flip_summary_csv(results_path, mode_a=mode_a, mode_b=mode_b)



# ============================================================
# RUN FOLDER OUTPUT OPTIONS
# ============================================================

# If True, every run creates one dedicated folder named from the sweep output
# filename stem. The raw sweep CSV, polar_flip CSV, beta2 CSV, octave-span
# CSV, beta2 plots, and min-beta2 field-profile images are all saved inside that folder.
SAVE_EACH_RUN_IN_DEDICATED_FOLDER = True
RUN_FOLDER_PREFIX = ""  # Empty: output folder uses the rvXXt_... basename directly
USE_RV_PREFIX_FOR_OUTPUT_FILES = True
USE_RV_PREFIX_FOR_OUTPUT_FOLDERS = True

# ============================================================
# POST-SWEEP BETA2 + OCTAVE-SPAN ANALYSIS OPTIONS
# ============================================================

# Backward-compatible internal names used by the existing beta2 functions.
# Change the user-facing controls above, not these aliases.
RUN_BETA2_POSTPROCESSING = RUN_DISPERSION_BETA2_ANALYSIS
MAKE_BETA2_PLOTS = MAKE_DISPERSION_BETA2_PLOTS
BETA2_MODE_INDEX = DISPERSION_BETA2_MODE_INDEX  # legacy alias; can be "all" in this version


def beta2_mode_indices_to_process(raw_df=None):
    """Return the list of mode indices to use for beta/beta1/beta2 post-processing.

    DISPERSION_BETA2_MODE_INDEX / BETA2_MODE_INDEX accepts:
      - "all"       -> process every simulated mode from 1..NUM_MODES
      - an int       -> process only that mode
      - a list/tuple -> process those modes, e.g. [1, 2]

    When raw_df is given, modes with no beta_mode_N_rad_per_m column are skipped.
    """
    requested = BETA2_MODE_INDEX
    if isinstance(requested, str) and requested.strip().lower() in {"all", "*"}:
        modes = list(range(1, int(NUM_MODES) + 1))
    elif isinstance(requested, (list, tuple, set)):
        modes = [int(m) for m in requested]
    else:
        modes = [int(requested)]

    # Deduplicate while preserving order and keep sensible indices only.
    out = []
    for m in modes:
        if m < 1 or m in out:
            continue
        if raw_df is not None and f"beta_mode_{m}_rad_per_m" not in raw_df.columns:
            continue
        out.append(m)
    return out


def beta2_mode_selection_label(raw_df=None):
    modes = beta2_mode_indices_to_process(raw_df)
    if len(modes) == int(NUM_MODES) and modes == list(range(1, int(NUM_MODES) + 1)):
        return f"allmodes1-{int(NUM_MODES)}"
    if len(modes) == 1:
        return f"mode{modes[0]}"
    return "modes" + "-".join(str(m) for m in modes)


# ============================================================
# MATPLOTLIB LABELS FOR INTEGRATED DISPERSION PLOTS
# ============================================================
# These names are used by the restored beta/dispersion plotting functions.
# They are defined here explicitly so the dual-analysis script remains
# self-contained and does not depend on labels from older standalone files.
MPL_LABEL_BETA = r"$\beta$ (rad/m)"
MPL_LABEL_BETA1 = r"$\beta_1$ (s/m)"
# Multiplying beta2 [s^2/m] by 1e24 gives ps^2/m (not ps^2/km).
# Older internal column names retain "per_km" for backward compatibility, but
# all new labels and explicit alias columns use the physically correct unit.
MPL_LABEL_BETA2_PS2_PER_KM = r"$\beta_2$ (ps$^2$/m)"

MPL_TITLE_RAW_BETA = r"Propagation constant $\beta$"
MPL_TITLE_RAW_BETA1 = r"Group-delay parameter $\beta_1$"
MPL_TITLE_RAW_BETA2 = r"Group-velocity dispersion $\beta_2$"

# Standard beta2 post-processing pipeline imported from v2std_beta2_raw+smo.py.
# It produces both:
#   1) raw/no-treatment beta2: raw beta -> raw beta1 -> raw beta2
#   2) smoothed beta2: beta smoothing -> beta1 smoothing -> beta2 smoothing
#
# IMPORTANT: the numerical conversion (*1e24) is beta2 in ps^2/m.
# Legacy column names containing "per_km" are retained for compatibility.

# --- beta smoothing BEFORE calculating beta1 ---
beta_smooth_passes  = 30
beta_smooth_window = 31
beta_poly_order = 3

# --- beta1 smoothing BEFORE calculating beta2 ---
beta1_smooth_passes = 30
beta1_smooth_window = 31
beta1_poly_order = 3

# --- beta2 smoothing AFTER calculating beta2, BEFORE plotting ---
beta2_smooth_passes = 30
beta2_smooth_window = 31
beta2_poly_order = 3

# Backward-compatible aliases used by a few report/header strings.
BETA2_SMOOTHING_LAYERS = 0
BETA2_SMOOTHING_REPEATS_PER_LAYER = beta_smooth_passes
BETA2_SAVGOL_WINDOW = max(beta_smooth_window, beta1_smooth_window, beta2_smooth_window)
BETA2_SAVGOL_POLYORDER = max(beta_poly_order, beta1_poly_order, beta2_poly_order)
BETA2_FINAL_REPEATS_DIVISOR = 1

# Plot limits in ps^2/km. One broad plot and one zoomed plot per thickness.
BETA2_PLOT_YLIMS = [(-1.0, 0.9), (-1.0, 0.9)]

calculation_label_for_filename = (
    f"betaSmooth{beta_smooth_passes}x_win{beta_smooth_window}_p{beta_poly_order}__"
    f"beta1Smooth{beta1_smooth_passes}x_win{beta1_smooth_window}_p{beta1_poly_order}__"
    f"beta2Smooth{beta2_smooth_passes}x_win{beta2_smooth_window}_p{beta2_poly_order}"
)

calculation_label_for_plot = (
    f"β smooth {beta_smooth_passes}x win {beta_smooth_window} p{beta_poly_order}, "
    f"β₁ smooth {beta1_smooth_passes}x win {beta1_smooth_window} p{beta1_poly_order}, "
    f"β₂ smooth {beta2_smooth_passes}x win {beta2_smooth_window} p{beta2_poly_order}"
)

BETA2_TAG = calculation_label_for_filename
BETA2_OCT_SUFFIX = "_oct-span"
BETA2_PLOT_SUFFIX = "_plots"
BETA2_PLOT_FOLDER_NAME = "beta2_plots"

# GUI field plotting parameters
QUIVER_STRIDE = 4
QUIVER_SCALE = 14
QUIVER_WIDTH = 0.006


@contextlib.contextmanager
def suppress_stdout_stderr():
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)
    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        yield
    finally:
        os.dup2(saved_stdout_fd, 1)
        os.dup2(saved_stderr_fd, 2)
        os.close(saved_stdout_fd)
        os.close(saved_stderr_fd)
        os.close(devnull_fd)
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass



def _select_mesh_preview_geometries(geometries):
    """Return representative (width_nm, thickness_nm) geometries for pre-run preview."""
    geometries = list(geometries)
    if not geometries:
        return []

    mode = str(globals().get("MESH_PREVIEW_GEOMETRIES", "first_middle_last")).strip().lower()
    if mode == "all":
        return geometries
    if mode == "first":
        return [geometries[0]]

    # Default: first, middle, last with duplicates removed.
    candidate_indices = [0, len(geometries) // 2, len(geometries) - 1]
    out = []
    for idx in candidate_indices:
        g = geometries[int(idx)]
        if not any(np.isclose(g[0], old[0]) and np.isclose(g[1], old[1]) for old in out):
            out.append(g)
    return out


def _mesh_preview_output_path(run_output_dir):
    return Path(run_output_dir) / f"{typed_output_prefix('mesh-preview')}.png"


def create_mesh_preview_figure(geometries_to_preview=None):
    """Create the pre-run preview of the actual no-silicon Dave-2015 stack.

    The preview uses the same vertical coordinates as build_modesolver():
      air / centred InGaP core / 200-nm SiOx / 1-um BCB / SiO2 lower half-space.
    It also reports the real MPB cell and grid used by each geometry.
    """
    if geometries_to_preview is None:
        geometries_to_preview = _select_mesh_preview_geometries(build_geometry_list_nm())
    geometries_to_preview = list(geometries_to_preview)
    if not geometries_to_preview:
        return None

    n_panels = len(geometries_to_preview)
    fig_width = max(6.0, 4.6 * n_panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_width, 5.4), squeeze=False)
    axes = axes.ravel()

    for ax, (width_nm, thickness_nm) in zip(axes, geometries_to_preview):
        sx_um, sy_um = simulation_cell_for_geometry_margin(width_nm, thickness_nm)
        res_geom = adaptive_resolution_for_geometry(width_nm, thickness_nm)
        dx_um = 1.0 / float(res_geom)
        x_min, x_max = -float(sx_um) / 2.0, float(sx_um) / 2.0
        y_min, y_max = -float(sy_um) / 2.0, float(sy_um) / 2.0
        nx = int(round(float(sx_um) * float(res_geom)))
        ny = int(round(float(sy_um) * float(res_geom)))

        width_um = float(width_nm) / 1000.0
        thickness_um = float(thickness_nm) / 1000.0
        core_bottom_y, core_top_y = core_y_bounds_um(thickness_um)
        siox_top = core_bottom_y
        siox_bottom = siox_top - float(DAVE2015_SIOX_THICKNESS_UM)
        bcb_top = siox_bottom
        bcb_bottom = bcb_top - float(DAVE2015_BCB_THICKNESS_UM)

        # Draw the same layer sequence used in the MPB geometry.
        ax.axhspan(core_top_y, y_max, alpha=0.05, label='Air')
        ax.axhspan(siox_bottom, siox_top, alpha=0.18, label='SiOx (SiO2 model)')
        ax.axhspan(bcb_bottom, bcb_top, alpha=0.28, label='BCB')
        ax.axhspan(y_min, bcb_bottom, alpha=0.12, label='SiO2 lower half-space')

        core_rect = plt.Rectangle(
            (-width_um / 2.0, core_bottom_y), width_um, thickness_um,
            fill=False, linewidth=2.2, label='InGaP core'
        )
        ax.add_patch(core_rect)

        for y_boundary in (core_bottom_y, core_top_y, siox_bottom, bcb_bottom):
            ax.axhline(y_boundary, linewidth=0.8, alpha=0.7)
        ax.axhline(0.0, linewidth=0.7, linestyle=':', alpha=0.7)

        total_grid_lines = nx + ny + 2
        if total_grid_lines <= int(MESH_PREVIEW_MAX_GRID_LINES):
            xs = np.arange(x_min, x_max + 0.5 * dx_um, dx_um)
            ys = np.arange(y_min, y_max + 0.5 * dx_um, dx_um)
            for x in xs:
                ax.axvline(x, linewidth=0.22, alpha=0.20)
            for y in ys:
                ax.axhline(y, linewidth=0.22, alpha=0.20)
        else:
            ax.text(0.02, 0.02, f'Grid: {nx} × {ny} pixels (too dense to draw fully)',
                    transform=ax.transAxes, fontsize=8, va='bottom')

        ax.text(
            0.5, 0.97,
            f'core {width_nm:g} × {thickness_nm:g} nm\n'
            f'cell {sx_um:g} × {sy_um:g} µm\n'
            f'{res_geom:g} px/µm; Δ={dx_um*1000:.1f} nm\n'
            f'raw MPB bands={NUM_SOLVER_BANDS}; saved modes={NUM_MODES}',
            transform=ax.transAxes, fontsize=8.3, ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.25', alpha=0.12)
        )

        ax.text(0.03, 0.83, 'Air', transform=ax.transAxes, fontsize=8)
        ax.text(0.03, 0.66, 'InGaP / SiOx', transform=ax.transAxes, fontsize=8)
        ax.text(0.03, 0.32, 'BCB', transform=ax.transAxes, fontsize=8)
        ax.text(0.03, 0.04, 'SiO2 (no silicon)', transform=ax.transAxes, fontsize=8)

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('x (µm)')
        ax.set_ylabel('y (µm)')
        ax.set_title(f'w={width_nm:g} nm, t={thickness_nm:g} nm')

    fig.suptitle(
        f'Pre-run MPB mesh and actual stack preview | {stack_name_for_filename()} | '
        f'no silicon | grid={ACTUAL_GRID_SPACING_NM:.3f} nm | RESOLUTION={RESOLUTION:g} px/µm',
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig

def show_mesh_preview_before_confirmation():
    """Open the mesh/profile preview window before asking whether to run."""
    if not globals().get("PREVIEW_MESH_BEFORE_CONFIRMATION", True):
        return None, []

    geometries_to_preview = _select_mesh_preview_geometries(build_geometry_list_nm())
    if not geometries_to_preview:
        return None, []

    print_summary_section("Pre-run mesh / simulation-cell preview", "=")
    if bool(globals().get("PER_GEOMETRY_SIMULATION_CELL_FROM_CORE_AND_MARGIN", False)):
        print(f"Cell size               : per geometry = core size + 2×{SIMULATION_CELL_MARGIN_NM:g} nm margin")
        for w_prev, t_prev in geometries_to_preview:
            sx_prev, sy_prev = simulation_cell_for_geometry_margin(w_prev, t_prev)
            print(f"  preview w={w_prev:g} nm, t={t_prev:g} nm -> SX={sx_prev:g} um, SY={sy_prev:g} um")
    else:
        print(f"Cell size               : {SX_UM:g} um × {SY_UM:g} um")
    print(f"Core centred in cell    : {CENTER_WAVEGUIDE_CORE_IN_CELL}")
    print(f"Resolution              : {RESOLUTION:g} pixels/um")
    print(f"Grid pitch              : {1000.0 / float(RESOLUTION):.3f} nm")
    print(f"Preview geometries      : {[(int(round(w)), int(round(t))) for w, t in geometries_to_preview]} as (width_nm, thickness_nm)")
    print("Close the preview window to return to the Y/N launch prompt.\n")

    fig = create_mesh_preview_figure(geometries_to_preview)
    if fig is not None:
        try:
            plt.show(block=True)
        except TypeError:
            plt.show()
    return fig, geometries_to_preview


def save_mesh_preview_figure(run_output_dir, geometries_to_preview):
    if not globals().get("SAVE_MESH_PREVIEW_AFTER_CONFIRMATION", True):
        return None
    fig = create_mesh_preview_figure(geometries_to_preview)
    if fig is None:
        return None
    out_path = _mesh_preview_output_path(run_output_dir)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path

def ask_yes_no(prompt):
    while True:
        reply = input(prompt).strip().lower()
        if reply in {"y", "yes"}:
            return True
        if reply in {"n", "no"}:
            return False
        print("Please answer with Y or N.")


def format_seconds(seconds):
    seconds = max(0, int(round(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:d}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m:d}m {s:02d}s"
    return f"{s:d}s"


def estimate_seconds_per_solve():
    """
    Rough empirical estimate for one geometry/wavelength MPB solve.

    The scaling is deliberately simple. It is meant to warn the user before
    launching a long sweep, not to be a precise benchmark. Recalibrate
    ESTIMATE_SECONDS_PER_SOLVE_AT_RES24 after a representative run on the
    same machine.
    """
    res_factor = (float(RESOLUTION) / 24.0) ** float(ESTIMATE_RESOLUTION_SCALING_POWER)
    return float(ESTIMATE_SECONDS_PER_SOLVE_AT_RES24) * res_factor


def estimate_total_runtime_seconds(total_solves):
    seconds_mid = float(total_solves) * estimate_seconds_per_solve()
    seconds_low = seconds_mid * float(ESTIMATE_UNCERTAINTY_FACTOR_LOW)
    seconds_high = seconds_mid * float(ESTIMATE_UNCERTAINTY_FACTOR_HIGH)
    return seconds_low, seconds_mid, seconds_high


def print_runtime_estimate(total_solves):
    seconds_low, seconds_mid, seconds_high = estimate_total_runtime_seconds(total_solves)
    seconds_per_solve = estimate_seconds_per_solve()

    title = "Estimated runtime before launch"
    print(title)
    print("-" * len(title))
    print(f"Total MPB solves           : {total_solves}")
    print(f"Assumed seconds per solve  : {seconds_per_solve:.2f} s")
    print(f"Central estimate           : {format_seconds(seconds_mid)}")
    print(f"Rough range                : {format_seconds(seconds_low)} to {format_seconds(seconds_high)}")
def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


def safe_minmax(values):
    values = np.array(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    return float(np.min(values)), float(np.max(values))


def build_run_report_lines(
    status,
    start_time=None,
    end_time=None,
    total_solves=None,
    solve_counter=None,
    total_failures=None,
    extra=None,
):
    elapsed_s = None
    if start_time is not None:
        elapsed_s = (end_time if end_time is not None else time.time()) - start_time

    avg_s_per_solve = np.nan
    solves_per_hour = np.nan
    if elapsed_s is not None and solve_counter and solve_counter > 0:
        avg_s_per_solve = elapsed_s / solve_counter
        if elapsed_s > 0:
            solves_per_hour = 3600.0 * solve_counter / elapsed_s

    wl_min, wl_max = safe_minmax(wavelengths_um)
    frq_min, frq_max = safe_minmax(frequencies_THz)

    generated_at = now_iso()
    lines = [
        REPORT_BEGIN,
        "# Simulation Summary",
        f"# Code version      : {run_source_label_for_filename()}",
        f"# Date generated    : {generated_at}",
        f"# Material system   : {stack_name_for_filename()}",
        f"# Simulation target : {SIMULATION_TARGET}",
        f"# Python file       : {Path(__file__).name}",
        "# ------------------------------------------------------------",
        f"# status: {status}",
        f"# timestamp: {generated_at}",
        f"# machine_hostname: {socket.gethostname()}",
        f"# machine_platform: {platform.platform()}",
        f"# machine_processor: {platform.processor()}",
        f"# python_version: {platform.python_version()}",
        f"# script: {Path(__file__).name}",
        f"# output_naming_mode: {'auto_from_current_settings' if AUTO_OUTPUT_NAMING_FROM_CURRENT_SETTINGS else 'manual_custom_surname'}",
        f"# output_run_label: {output_run_label_for_filename()}",
        f"# run_source_label_legacy: {run_source_label_for_filename()}",
        f"# working_directory: {Path.cwd()}",
        f"# core_material: {CORE_MATERIAL_NAME}",
        f"# substrate_material: {SUBSTRATE_MATERIAL_NAME}",
        f"# top_cladding: {TOP_CLADDING_MATERIAL_NAME}",
        f"# dave2015_exact_stack_enable: {DAVE2015_EXACT_STACK_ENABLE}",
        f"# dave2015_siox_thickness_um: {DAVE2015_SIOX_THICKNESS_UM}",
        f"# dave2015_bcb_thickness_um: {DAVE2015_BCB_THICKNESS_UM}",
        f"# dave2015_thermal_sio2_thickness_um: {DAVE2015_THERMAL_SIO2_THICKNESS_UM}",
        f"# dave2015_bcb_index: {DAVE2015_BCB_INDEX}",
        f"# dave2015_silicon_index: {DAVE2015_SILICON_INDEX}",
        f"# core_index_file: {core_model_filename}",
        f"# substrate_index_file: {substrate_model_filename}",
        f"# top_index_file: {top_model_filename}",
        f"# resolution: {RESOLUTION}",
        f"# use_physical_grid_spacing: {USE_PHYSICAL_GRID_SPACING}",
        f"# requested_grid_spacing_nm: {GRID_SPACING_NM}",
        f"# actual_grid_spacing_nm: {ACTUAL_GRID_SPACING_NM}",
        f"# simulation_window_um: SX={SX_UM}, SY={SY_UM}",
        f"# core_center_y_um: {CORE_CENTER_Y_UM}",
        f"# auto_simulation_cell_from_largest_core_and_margin: {AUTO_SIMULATION_CELL_FROM_LARGEST_CORE_AND_MARGIN}",
        f"# simulation_cell_margin_nm: {SIMULATION_CELL_MARGIN_NM}",
        f"# bend_waveguide_enable: {BEND_WAVEGUIDE_ENABLE}",
        f"# bend_radius_um: {BEND_RADIUS_UM if BEND_WAVEGUIDE_ENABLE else 'disabled'}",
        f"# bend_radial_slices: {BEND_RADIAL_SLICES if BEND_WAVEGUIDE_ENABLE else 'disabled'}",
        f"# bend_conformal_model: {BEND_CONFORMAL_MODEL if BEND_WAVEGUIDE_ENABLE else 'disabled'}",
        f"# bend_module_scope: conformal effective-index cross-section; no direct bend-loss/Q/coupler model",
        f"# num_modes: {NUM_MODES}",
        f"# num_solver_bands_internal: {NUM_SOLVER_BANDS}",
        f"# mode_type_ratio_threshold: {MODE_TYPE_RATIO_THRESHOLD}",
        f"# physical_mode_sorting: {PHYSICAL_MODE_SORTING}",
        f"# overlap_mode_tracking: {OVERLAP_MODE_TRACKING}",
        f"# mode_overlap_track_min_score: {MODE_OVERLAP_TRACK_MIN_SCORE}",
        f"# mode_overlap_track_assignment: {MODE_OVERLAP_TRACK_ASSIGNMENT}",
        f"# mode_overlap_track_always_use_overlap_if_available: {MODE_OVERLAP_TRACK_ALWAYS_USE_OVERLAP_IF_AVAILABLE}",
        f"# mode_output_convention: modes_sorted_by_descending_neff__type_column_reports_TE_TM_Hybrid",
        f"# mode_spatial_order_convention: dominant-component lobe counting in core reports TE00_TE10_TE01_TM00_TM10_TM01_or_Hybrid/Unknown",
        f"# mode_guidance_convention: guided if neff >= max(n_sub, 1.0) + GUIDED_NEFF_MARGIN; otherwise leaky_or_below_light_line",
        f"# guided_neff_margin: {GUIDED_NEFF_MARGIN}",
        f"# beta2_analysis_use_guided_points_only: {BETA2_ANALYSIS_USE_GUIDED_POINTS_ONLY}",
        f"# dispersion_viewer_show_leaky_points: {DISPERSION_VIEWER_SHOW_LEAKY_POINTS}",
        f"# saved_dispersion_plots_show_leaky_points: {SAVED_DISPERSION_PLOTS_SHOW_LEAKY_POINTS}",
        f"# Aeff_definition: (int_all eps_absE2_dA)^2/(int_core eps2_absE4_dA) in um^2",
        f"# geometry_sweep_mode: {get_geometry_sweep_summary()['mode']}",
        f"# geometry_count: {get_geometry_sweep_summary()['n_geometries']}",
        f"# width_values_nm: {list(map(float, get_geometry_sweep_summary()['widths_unique']))}",
        f"# thickness_values_nm: {list(map(float, get_geometry_sweep_summary()['thicknesses_unique']))}",
        f"# geometry_pairs_internal_width_thickness_nm: {get_geometry_sweep_summary()['geometries']}",
        f"# geometry_pairs_input_thickness_width_nm: {geometry_pairs_as_thickness_width()}",
        f"# sweep_wavelength_um_actual: {wl_min:.9f} to {wl_max:.9f}",
        f"# sweep_frequency_THz_actual: {frq_min:.9f} to {frq_max:.9f}",
        f"# auto_spectral_sweep_from_material_limits: {AUTO_SPECTRAL_SWEEP_FROM_MATERIAL_LIMITS}",
        f"# auto_spectral_sweep_points: {AUTO_SPECTRAL_SWEEP_POINTS}",
        f"# manual_spectral_sweep_from_650nm_to_core_model_end: {MANUAL_SPECTRAL_SWEEP_FROM_650NM_TO_CORE_MODEL_END}",
        f"# spectral_start_wavelength_um_requested: {SPECTRAL_START_WAVELENGTH_UM}",
        f"# spectral_end_wavelength_um_requested: {SPECTRAL_END_WAVELENGTH_UM if SPECTRAL_END_WAVELENGTH_UM is not None else 'core_model_max'}",
        f"# spectral_require_all_materials_valid: {SPECTRAL_REQUIRE_ALL_MATERIALS_VALID}",
        f"# spectral_clip_request_to_available_model_overlap: {globals().get('SPECTRAL_CLIP_REQUEST_TO_AVAILABLE_MODEL_OVERLAP', False)}",
        f"# total_planned_solves: {total_solves}",
        f"# estimated_seconds_per_solve_initial: {estimate_seconds_per_solve():.6f}",
        f"# estimated_total_runtime_seconds_initial: {estimate_total_runtime_seconds(total_solves)[1]:.3f}",
        f"# estimated_total_runtime_hms_initial: {format_seconds(estimate_total_runtime_seconds(total_solves)[1])}",
        f"# completed_solves: {solve_counter}",
        f"# failed_solves: {total_failures}",
    ]

    if elapsed_s is not None:
        lines.extend([
            f"# elapsed_seconds: {elapsed_s:.3f}",
            f"# elapsed_hms: {format_seconds(elapsed_s)}",
            f"# average_seconds_per_solve: {avg_s_per_solve:.6f}",
            f"# solves_per_hour: {solves_per_hour:.3f}",
        ])

    if extra:
        for key, value in extra.items():
            lines.append(f"# {key}: {value}")

    lines.append(REPORT_END)
    return lines


def write_report_header(file_handle, report_lines):
    for line in report_lines:
        file_handle.write(line + "\n")


def replace_report_header(csv_path, new_report_lines):
    csv_path = Path(csv_path)

    with open(csv_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    start_idx = None
    end_idx = None

    for i, line in enumerate(lines):
        if line.strip() == REPORT_BEGIN:
            start_idx = i
        if line.strip() == REPORT_END and start_idx is not None:
            end_idx = i
            break

    new_block = [line + "\n" for line in new_report_lines]

    if start_idx is not None and end_idx is not None:
        lines = lines[:start_idx] + new_block + lines[end_idx + 1:]
    else:
        lines = new_block + lines

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        f.writelines(lines)


def build_summary_output_filename():
    return f"{typed_output_prefix('summary')}.txt"


def write_simple_simulation_summary(run_output_dir, status="completed", extra_files=None):
    """Write the short, human-readable provenance summary requested for every run."""
    run_output_dir = Path(run_output_dir)
    run_output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_output_dir / build_summary_output_filename()
    geom = get_geometry_sweep_summary()
    wl_min, wl_max = safe_minmax(wavelengths_um)
    lines = [
        "=" * 60,
        "Simulation Summary",
        "=" * 60,
        "",
        f"Code version      : {run_source_label_for_filename()}",
        f"Date generated    : {now_iso()}",
        f"Material system   : {stack_name_for_filename()}",
        f"Simulation target : {SIMULATION_TARGET}",
        f"Python file       : {Path(__file__).name}",
        f"Status            : {status}",
        "",
        "Sweep",
        "-----",
        f"Geometry mode     : {geom['mode']}",
        f"Geometries        : {geom['n_geometries']}",
        f"Thicknesses (nm)  : {list(map(float, geom['thicknesses_unique']))}",
        f"Widths (nm)       : {list(map(float, geom['widths_unique']))}",
        f"Wavelength (um)   : {wl_min:.6f} to {wl_max:.6f}",
        f"Output modes      : {NUM_MODES}",
        f"Solver bands      : {NUM_SOLVER_BANDS}",
        f"Resolution        : {RESOLUTION} pixels/um",
        "",
        "Modelling note",
        "--------------",
        "The silicon substrate is intentionally omitted from the MPB geometry",
        "to avoid substrate-localized slab modes. The SiO2 region continues",
        "downward as the lower half-space while the paper's upper stack is retained.",
    ]
    if extra_files:
        lines.extend(["", "Generated files", "---------------"])
        lines.extend(f"- {Path(p).name}" for p in extra_files if p is not None)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def print_progress_bar(current, total, start_time, width=36, prefix="Progress"):
    frac = current / total if total > 0 else 1.0
    filled = int(round(width * frac))
    bar = "#" * filled + "-" * (width - filled)

    elapsed = time.time() - start_time
    eta = elapsed * (total - current) / current if current > 0 else 0.0

    msg = (
        f"\r{prefix} [{bar}] "
        f"{current}/{total} "
        f"({100.0 * frac:6.2f}%) | "
        f"elapsed {format_seconds(elapsed)} | "
        f"ETA {format_seconds(eta)}"
    )
    print(msg, end="", flush=True)

    if current >= total:
        print()



# Safe defaults for material-model source reporting in the pre-run summary.
# These are overwritten in main() after the refractive-index models are loaded.
core_model_source_label = "not loaded yet"
core_model_source_kind = "unknown"
core_model_filename = ""
substrate_model_source_label = "not loaded yet"
substrate_model_source_kind = "unknown"
substrate_model_filename = ""



def parse_material_system_entry(entry):
    """Return (core, substrate, top_cladding) from either a tuple/list or compact string.

    Compact strings use the form "core-substrate-top", for example
    "SiN-SiO2-Air" or "SiN-SiO2-SiO2".
    """
    if isinstance(entry, str):
        parts = [p.strip() for p in entry.split("-")]
        if len(parts) != 3 or any(p == "" for p in parts):
            raise ValueError(
                f"Invalid MATERIAL_SYSTEMS entry {entry!r}. Use 'core-substrate-top', "
                "for example 'SiN-SiO2-Air'."
            )
        return tuple(parts)

    if isinstance(entry, (tuple, list)) and len(entry) == 3:
        return tuple(str(x).strip() for x in entry)

    raise ValueError(
        f"Invalid MATERIAL_SYSTEMS entry {entry!r}. Use either 'core-substrate-top' "
        "or a 3-item tuple/list: (core, substrate, top_cladding)."
    )


def material_systems_to_run_as_tuples():
    return [parse_material_system_entry(x) for x in MATERIAL_SYSTEMS_TO_RUN]


def material_system_label(core, substrate, top):
    return safe_path_component(f"{core}-{substrate}-{top}")


def material_system_subfolder_name(index, core, substrate, top):
    return safe_path_component(f"{int(index):02d}_{material_system_label(core, substrate, top)}")


def build_material_system_batch_root_folder():
    """Common parent folder used when sweeping more than one material stack."""
    systems = material_systems_to_run_as_tuples()
    first = material_system_label(*systems[0]) if systems else "material-system"
    last = material_system_label(*systems[-1]) if systems else first
    system_tag = f"systems{len(systems)}_{first}_to_{last}"
    stem = f"{run_source_label_for_filename()}_material-system-sweep_{system_tag}"
    return Path.cwd() / safe_path_component(stem)


def print_summary_section(title, char="="):
    """Visually clear top-level block in the launch summary."""
    line = char * max(len(title) + 8, 38)
    print()
    print(line)
    print(f"  {title}")
    print(line)


def print_summary_subsection(title):
    """Visually clear subsection inside the launch summary."""
    line = "=" * max(len(title) + 4, 30)
    print()
    print(line)
    print(f"  {title}")
    print(line)

def print_material_system_sweep_plan(current_index=None, total_systems=None):
    """Print the material-system sweep status before the launch prompt."""
    print("\nMaterial-System Sweep")
    print("=====================")
    if RUN_MATERIAL_SYSTEM_SWEEP:
        systems = material_systems_to_run_as_tuples()
        print("Status                  : ENABLED")
        print(f"Systems to run          : {len(systems)}")
        print(f"Single confirmation     : {'YES' if MATERIAL_SYSTEM_SWEEP_SINGLE_CONFIRMATION else 'NO'}")
        if current_index is not None and total_systems is not None:
            print(f"Current system          : {current_index}/{total_systems}")
        print("System list:")
        for i, system in enumerate(systems, start=1):
            try:
                core, substrate, top = system
            except Exception:
                core, substrate, top = ("?", "?", "?")
            marker = " <-- current" if (current_index is not None and i == int(current_index)) else ""
            print(f"  [{i}] Core={core} | Substrate={substrate} | Top={top}{marker}")
    else:
        print("Status                  : DISABLED")
        print("Systems to run          : 1")
        print(f"Current system          : Core={CORE_MATERIAL_NAME} | Substrate={SUBSTRATE_MATERIAL_NAME} | Top={TOP_CLADDING_MATERIAL_NAME}")
    print()

def print_geometry_sweep_plan(results_path):
    geom_summary = get_geometry_sweep_summary()
    geometries = geom_summary["geometries"]

    spectral = get_active_spectral_values()
    spectral_vals = spectral["values"]
    spectral_tag = spectral["tag"]

    modes = list(range(1, NUM_MODES + 1))
    systems = material_systems_to_run_as_tuples() if RUN_MATERIAL_SYSTEM_SWEEP else [
        (CORE_MATERIAL_NAME, SUBSTRATE_MATERIAL_NAME, TOP_CLADDING_MATERIAL_NAME)
    ]

    total_solves_current_system = len(geometries) * len(spectral_vals)
    total_solves = total_solves_current_system * len(systems)
    total_cases = total_solves * len(modes)

    print_summary_section("Sweep launch summary", "=")

    print_summary_subsection("Material systems")
    print(f"Sweep enabled     : {'YES' if RUN_MATERIAL_SYSTEM_SWEEP else 'NO'}")
    print(f"Number of systems : {len(systems)}")
    print("System order      : (core, substrate, top cladding)")
    for i, (core, substrate, top) in enumerate(systems, start=1):
        print(f"  [{i}] ({core}, {substrate}, {top})")

    print_summary_subsection("Material models for this run")
    print(f"Core material     : {CORE_MATERIAL_NAME} ({core_model_source_label}; {core_model_source_kind})")
    print(f"Substrate         : {SUBSTRATE_MATERIAL_NAME} ({substrate_model_source_label}; {substrate_model_source_kind})")
    print(f"Top cladding      : {TOP_CLADDING_MATERIAL_NAME} ({top_model_source_label}; {top_model_source_kind})")

    print_summary_subsection("Geometry")
    print(f"Mode              : {geom_summary['mode']}")
    print(f"Number of pairs   : {geom_summary['n_geometries']}")
    print(f"Width range       : {geom_summary['width_min']:g} to {geom_summary['width_max']:g} [nm] ({len(geom_summary['widths_unique'])} unique)")
    print(f"Thickness range   : {geom_summary['thickness_min']:g} to {geom_summary['thickness_max']:g} [nm] ({len(geom_summary['thicknesses_unique'])} unique)")
    print(f"Physical grid     : {'YES' if USE_PHYSICAL_GRID_SPACING else 'NO'}")
    print(f"Requested grid    : {GRID_SPACING_NM:g} nm/pixel" if USE_PHYSICAL_GRID_SPACING else "Requested grid    : disabled")
    print(f"Resolution        : {RESOLUTION} [pixels/um]")
    print(f"Actual grid pitch : {ACTUAL_GRID_SPACING_NM:.3f} nm/pixel")
    print(f"Simulation window : per-geometry margin={SIMULATION_CELL_MARGIN_NM:g} nm each side" if PER_GEOMETRY_SIMULATION_CELL_FROM_CORE_AND_MARGIN else f"Simulation window : SX={SX_UM:g} um, SY={SY_UM:g} um")
    if AUTO_SIMULATION_CELL_FROM_LARGEST_CORE_AND_MARGIN:
        print(f"Auto box margin   : {SIMULATION_CELL_MARGIN_NM:g} nm each side of largest core")
    print(f"Bend/ring module  : {'ON' if BEND_WAVEGUIDE_ENABLE else 'OFF'}")
    if BEND_WAVEGUIDE_ENABLE:
        print(f"Bend radius       : {BEND_RADIUS_UM:g} um")
        print(f"Ring circumference: {2.0 * np.pi * float(BEND_RADIUS_UM):.6g} um")
        print(f"Bend model        : {BEND_CONFORMAL_MODEL}, radial slices={BEND_RADIAL_SLICES}")

    if geom_summary["mode"] == "grid":
        width_vals = expand_comsol_style_values(WIDTH_VALUES_NM, label="WIDTH_VALUES_NM")
        thickness_vals = expand_comsol_style_values(THICKNESS_VALUES_NM, label="THICKNESS_VALUES_NM")
        print(f"Width values      : {list(width_vals)} [nm]")
        print(f"Thickness values  : {list(thickness_vals)} [nm]")
    else:
        preview = geometry_pairs_as_thickness_width()[:10]
        print("Pair order        : (thickness_nm, width_nm)")
        print(f"Pairs preview     : {preview}" + (" ..." if len(geometries) > 10 else ""))

    print_summary_subsection(tag_to_pretty_name(spectral_tag))
    for item in get_sweep_spec():
        tag = item["tag"]
        if tag in {"geom", "mod"} or tag != spectral_tag:
            continue
        unit = tag_to_unit(tag)
        if "value" in item:
            value = item["value"]
            if tag == "mod":
                print(f"Values            : {int(round(value))}")
            else:
                print(f"Values            : {format_name_number(value)}" + (f" [{unit}]" if unit else ""))
        else:
            start = item["start"]
            step = item["step"]
            stop = item["stop"]
            print(f"Values            : range({round(float(start), 6)}, {round(float(abs(step)), 6)}, {round(float(stop), 6)})" + (f" [{unit}]" if unit else ""))
        print(f"Number of points  : {len(spectral_vals)}")

    if spectral_tag == "frq":
        wavelength_vals_nm = 1000.0 * (299.792458 / spectral_vals)
        wavelength_step_vals_nm = np.abs(np.diff(wavelength_vals_nm))
        print_summary_subsection("Equivalent wavelength")
        print(f"Values            : {round(float(np.min(wavelength_vals_nm)), 6)} to {round(float(np.max(wavelength_vals_nm)), 6)} [nm]")
        if len(wavelength_step_vals_nm) > 0:
            print(f"Step range        : {round(float(np.min(wavelength_step_vals_nm)), 6)} to {round(float(np.max(wavelength_step_vals_nm)), 6)} [nm]")
        else:
            print("Step range        : single point")
        print(f"Number of points  : {len(wavelength_vals_nm)}")
    elif spectral_tag == "wvl":
        frequency_vals_thz = 299.792458 / spectral_vals
        frequency_step_vals_thz = np.abs(np.diff(frequency_vals_thz))
        print_summary_subsection("Equivalent frequency")
        print(f"Values            : {round(float(np.min(frequency_vals_thz)), 6)} to {round(float(np.max(frequency_vals_thz)), 6)} [THz]")
        if len(frequency_step_vals_thz) > 0:
            print(f"Step range        : {round(float(np.min(frequency_step_vals_thz)), 6)} to {round(float(np.max(frequency_step_vals_thz)), 6)} [THz]")
        else:
            print("Step range        : single point")
        print(f"Number of points  : {len(frequency_vals_thz)}")

    print_summary_subsection("Modes")
    print(f"Values            : {NUM_MODES}")
    print("Number of points  : 1")

    print_summary_subsection("Outputs you will receive")
    print("For EACH material stack, the run creates a dedicated output folder containing:")
    print("  - full-map CSV: wavelength/frequency, neff, beta, mode type, guidance status, Aeff and field metrics")
    if RUN_DISPERSION_BETA2_ANALYSIS:
        print("  - beta2 CSV for the selected modes, including raw and smoothed dispersion quantities")
        print("  - octave-span summary CSV")
        if MAKE_DISPERSION_BETA2_PLOTS:
            print("  - saved neff/beta/beta1/beta2 plots organized by thickness and width")
    if SAVE_FIELD_PROFILES:
        print("  - electric-field profile PNGs for the configured wavelengths and modes")
    if SAVE_MESH_PREVIEW_AFTER_CONFIRMATION:
        print("  - saved mesh/simulation-cell preview PNG")
    print("  - GUI-only Python relauncher for reopening saved interactive results without rerunning the sweep")
    if RUN_POLAR_FLIP_ANALYSIS:
        print("  - polarization-flipping summary CSV")
    print("After both stacks finish, interactive field and numerical-results GUI windows are opened.")



def load_csv(file_path):
    """
    Load a sweep CSV even when it has a commented run-report block at the top.

    np.genfromtxt(names=True) can incorrectly treat the first commented
    report line as the header. Here we explicitly locate the real data header.
    """
    file_path = Path(file_path)

    with open(file_path, "r", encoding="utf-8-sig") as f:
        lines = f.readlines()

    header_idx = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith("width_nm,"):
            header_idx = i
            break

    if header_idx is None:
        raise ValueError(f"Could not find the data header line beginning with 'width_nm,' in {file_path}")

    data_text = "".join(lines[header_idx:])

    data = np.genfromtxt(
        io.StringIO(data_text),
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8-sig",
        autostrip=True,
        invalid_raise=False,
    )

    if data.size == 0:
        raise ValueError(f"No data could be read from {file_path}")

    if data.shape == ():
        data = np.array([data], dtype=data.dtype)

    return data


def sweep_data_to_dataframe(data):
    """Convert load_csv() structured-array output or an existing DataFrame to a DataFrame."""
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if data is None:
        return pd.DataFrame()
    try:
        if getattr(data, "dtype", None) is not None and data.dtype.names:
            return pd.DataFrame.from_records(data)
    except Exception:
        pass
    try:
        return pd.DataFrame(data)
    except Exception:
        return pd.DataFrame()


def load_sweep_csv_dataframe(file_path):
    """Load the full-neff sweep CSV directly as a pandas DataFrame."""
    return sweep_data_to_dataframe(load_csv(file_path))


def load_beta2_csv_dataframe(file_path):
    """Load a beta2 CSV that may contain commented report headers."""
    try:
        return pd.read_csv(file_path, comment="#")
    except Exception:
        return pd.DataFrame()


def load_optical_constant_section(file_path, value_column="n"):
    """
    Robust loader for optical-constant CSV files.

    Supports both:
    - simple 2-column CSV with header like: wl,n
    - multi-section CSV where a second section starts later, e.g.:
        wl,n
        ...

        wl,k
        ...

    Returns two float arrays: wavelength_um, value
    """
    rows = []
    in_target_section = False

    with open(file_path, "r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()

            if not line:
                if in_target_section:
                    break
                continue

            parts = [p.strip() for p in line.split(",")]

            if len(parts) < 2:
                if in_target_section:
                    break
                continue

            first = parts[0].lower()
            second = parts[1].lower()

            if first == "wl" and second == value_column.lower():
                in_target_section = True
                continue

            if first == "wl" and second != value_column.lower():
                if in_target_section:
                    break
                continue

            if not in_target_section:
                continue

            try:
                wl_val = float(parts[0])
                y_val = float(parts[1])
                rows.append((wl_val, y_val))
            except Exception:
                if in_target_section:
                    break

    if not rows:
        raise ValueError(
            f"Could not find a valid 'wl,{value_column}' section in {file_path}"
        )

    arr = np.array(rows, dtype=float)
    return unique_sorted_xy(arr[:, 0], arr[:, 1])



def material_model_filename(material_name, explicit_file=None):
    """Return the preferred n-model CSV filename for a material name."""
    if explicit_file:
        return explicit_file
    key = str(material_name).strip()
    if key in MATERIAL_N_MODEL_FILES:
        return MATERIAL_N_MODEL_FILES[key]
    # Case-insensitive fallback.
    for k, v in MATERIAL_N_MODEL_FILES.items():
        if k.lower() == key.lower():
            return v
    raise KeyError(
        f"No n-model filename is configured for material {material_name!r}. "
        f"Known materials: {', '.join(sorted(MATERIAL_N_MODEL_FILES))}"
    )


def embedded_n_model_text_for_filename(filename):
    """Return embedded CSV text for a model filename, or None if unavailable."""
    fname = Path(str(filename)).name
    if fname in EMBEDDED_N_MODEL_CSV_BY_FILENAME:
        return EMBEDDED_N_MODEL_CSV_BY_FILENAME[fname]
    # Useful aliases for older script defaults.
    alias = EMBEDDED_N_MODEL_FILENAME_ALIASES.get(fname)
    if alias is not None:
        return EMBEDDED_N_MODEL_CSV_BY_FILENAME.get(alias)
    return None


def load_n_model_for_material(material_name, explicit_file=None, search_dir=None):
    """
    Load an n(wavelength) model from an external CSV if available, otherwise
    from an embedded hardcoded CSV table near the bottom of this script.

    Returns: wl_um, n_array, source_label, source_kind, filename_used
    """
    filename = material_model_filename(material_name, explicit_file=explicit_file)
    fname = Path(str(filename)).name
    base = Path(search_dir) if search_dir is not None else Path(__file__).resolve().parent
    path = base / filename

    if path.exists():
        wl, n = load_optical_constant_section(path, value_column="n")
        return wl, n, fname, "external CSV", fname

    embedded_text = embedded_n_model_text_for_filename(fname)
    if embedded_text is not None:
        # Robust embedded-CSV reader.
        # Some embedded blocks may contain header/comment lines; this keeps only numeric wl,n rows.
        data = pd.read_csv(
            io.StringIO(embedded_text),
            comment="#",
            header=0,
            names=["wl", "n"],
        )
        data["wl"] = pd.to_numeric(data["wl"], errors="coerce")
        data["n"] = pd.to_numeric(data["n"], errors="coerce")
        data = data.dropna(subset=["wl", "n"])
        if data.empty:
            raise ValueError(f"Embedded n-model {fname} contains no numeric wl,n rows")
        wl, n = unique_sorted_xy(data["wl"].to_numpy(dtype=float), data["n"].to_numpy(dtype=float))
        return wl, n, f"embedded:{fname}", "embedded hardcoded table", fname

    raise FileNotFoundError(
        f"Could not find n-model CSV for {material_name}: {path}\n"
        f"No embedded fallback is available for {fname}.\n"
        f"Known embedded models: {', '.join(sorted(EMBEDDED_N_MODEL_CSV_BY_FILENAME))}"
    )


def is_air_material(material_name):
    return str(material_name).strip().lower() in {"air", "vacuum"}


def top_cladding_index_at_wavelength(wavelength_um):
    """Return top-cladding refractive index at wavelength_um."""
    if is_air_material(TOP_CLADDING_MATERIAL_NAME):
        return 1.0
    return interp_checked(wl_top_clad, n_top_clad, wavelength_um, TOP_CLADDING_MATERIAL_NAME)


def load_top_cladding_model(search_dir):
    """Return wl, n, source_label, source_kind, filename for top cladding."""
    if is_air_material(TOP_CLADDING_MATERIAL_NAME):
        wl = np.array([0.0, 1.0e9], dtype=float)
        n = np.array([1.0, 1.0], dtype=float)
        return wl, n, "constant n = 1.0", "analytic constant", "Air"
    return load_n_model_for_material(TOP_CLADDING_MATERIAL_NAME, explicit_file=TOP_CLADDING_N_MODEL_FILE, search_dir=search_dir)

def get_column(data, name):
    if name not in data.dtype.names:
        raise ValueError(f"Column '{name}' not found in {data.dtype.names}")

    raw = np.array(data[name])

    clean = []

    for val in raw:
        try:
            clean.append(float(val))
        except Exception:
            pass

    return np.array(clean, dtype=float)


def unique_sorted_xy(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    unique_x = []
    unique_y = []

    i = 0
    while i < len(x):
        x0 = x[i]
        j = i + 1
        bucket = [y[i]]
        while j < len(x) and np.isclose(x[j], x0, rtol=0, atol=1e-12):
            bucket.append(y[j])
            j += 1
        unique_x.append(x0)
        unique_y.append(np.mean(bucket))
        i = j

    return np.array(unique_x, dtype=float), np.array(unique_y, dtype=float)


def interp_checked(x, y, x0, label):
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    tol_abs = 1e-5

    if x0 < x_min - tol_abs or x0 > x_max + tol_abs:
        raise ValueError(
            f"{label}: requested value {x0:.9f} is outside range "
            f"[{x_min:.9f}, {x_max:.9f}]"
        )

    x0_clamped = min(max(float(x0), x_min), x_max)
    return float(np.interp(x0_clamped, x, y))



def bend_module_label():
    """Short human-readable bend/ring label used in reports and filenames."""
    if not BEND_WAVEGUIDE_ENABLE:
        return "straight"
    return f"bendR{format_name_number(BEND_RADIUS_UM, 3)}um_{str(BEND_CONFORMAL_MODEL).lower()}"


def bend_conformal_factor(x_um):
    """Return the conformal bend index multiplier at radial coordinate x_um.

    x_um is measured from the waveguide centreline. Positive x is the outer
    side of the bend; negative x is the inner side. The model mimics a circular
    bend of radius BEND_RADIUS_UM using a 2D transformed-index cross-section.
    """
    if not BEND_WAVEGUIDE_ENABLE:
        return 1.0

    R = float(BEND_RADIUS_UM)
    if not np.isfinite(R) or R <= 0:
        raise ValueError("BEND_RADIUS_UM must be a positive finite number when BEND_WAVEGUIDE_ENABLE=True")

    u = float(x_um) / R
    model = str(BEND_CONFORMAL_MODEL).strip().lower()
    if model in {"linear", "first_order", "first-order"}:
        factor = 1.0 + u
    elif model in {"exp", "exponential", "conformal"}:
        factor = float(np.exp(u))
    else:
        raise ValueError("BEND_CONFORMAL_MODEL must be 'linear' or 'exponential'")

    return max(float(BEND_MIN_INDEX_FACTOR), float(factor))


def bend_scaled_medium(base_index, x_um):
    """Material with conformal bend-scaled refractive index."""
    return mp.Medium(index=float(base_index) * bend_conformal_factor(x_um))


def build_straight_modesolver(n_core, n_sub, n_top, width_um, thickness_um):
    """Original straight-waveguide MPB cross-section."""
    core = mp.Medium(index=n_core)
    sio2 = mp.Medium(index=n_sub)
    top_clad = mp.Medium(index=n_top)

    core_bottom_y, core_top_y = core_y_bounds_um(thickness_um)

    if DAVE2015_EXACT_STACK_ENABLE:
        # Coordinates are referenced to the configured InGaP core centre.
        # Eigenmode stack from top to bottom:
        # air / InGaP / 200-nm SiOx / 1-um BCB / SiO2 lower half-space.
        #
        # The real fabricated device has silicon below the thick oxide. It is
        # deliberately omitted here: including a finite high-index silicon
        # region in a periodic MPB cell creates substrate-localized slab modes
        # that can be returned before the desired InGaP ridge mode.
        siox_top = core_bottom_y
        siox_bottom = siox_top - float(DAVE2015_SIOX_THICKNESS_UM)
        bcb_top = siox_bottom
        bcb_bottom = bcb_top - float(DAVE2015_BCB_THICKNESS_UM)
        oxide_top = bcb_bottom
        cell_bottom = -0.5 * float(SY_UM)

        if oxide_top <= cell_bottom:
            raise ValueError(
                "MANUAL_SY_UM is too small for the Dave2015 SiOx/BCB stack. "
                f"Need cell bottom below {oxide_top:.3f} um, got {cell_bottom:.3f} um."
            )

        bcb = mp.Medium(index=float(DAVE2015_BCB_INDEX))
        geometry = [
            # Extend SiO2 from the bottom of BCB to the lower cell boundary.
            # This removes the artificial silicon slab while retaining the
            # correct low-index optical environment below the waveguide.
            mp.Block(
                size=mp.Vector3(mp.inf, oxide_top - cell_bottom, mp.inf),
                center=mp.Vector3(0, 0.5 * (oxide_top + cell_bottom), 0),
                material=sio2,
            ),
            mp.Block(
                size=mp.Vector3(mp.inf, DAVE2015_BCB_THICKNESS_UM, mp.inf),
                center=mp.Vector3(0, 0.5 * (bcb_top + bcb_bottom), 0),
                material=bcb,
            ),
            mp.Block(
                size=mp.Vector3(mp.inf, DAVE2015_SIOX_THICKNESS_UM, mp.inf),
                center=mp.Vector3(0, 0.5 * (siox_top + siox_bottom), 0),
                material=sio2,
            ),
            mp.Block(
                size=mp.Vector3(width_um, thickness_um, mp.inf),
                center=mp.Vector3(0, 0.5 * (core_bottom_y + core_top_y), 0),
                material=core,
            ),
        ]
        return mpb.ModeSolver(
            geometry_lattice=mp.Lattice(size=mp.Vector3(SX_UM, SY_UM, 0)),
            geometry=geometry,
            resolution=RESOLUTION,
            num_bands=NUM_SOLVER_BANDS,
            default_material=top_clad,
            k_points=[mp.Vector3()],
        )

    substrate_height, substrate_center_y = substrate_block_geometry_um(thickness_um)

    geometry = []
    if substrate_height > 0:
        geometry.append(
            mp.Block(
                size=mp.Vector3(mp.inf, substrate_height, mp.inf),
                center=mp.Vector3(0, substrate_center_y, 0),
                material=sio2,
            )
        )
    geometry.append(
        mp.Block(
            size=mp.Vector3(width_um, thickness_um, mp.inf),
            center=mp.Vector3(0, 0.5 * (core_bottom_y + core_top_y), 0),
            material=core,
        )
    )

    return mpb.ModeSolver(
        geometry_lattice=mp.Lattice(size=mp.Vector3(SX_UM, SY_UM, 0)),
        geometry=geometry,
        resolution=RESOLUTION,
        num_bands=NUM_SOLVER_BANDS,
        default_material=top_clad,
        k_points=[mp.Vector3()],
    )


def build_bent_modesolver(n_core, n_sub, n_top, width_um, thickness_um):
    """Bent-waveguide/microring effective-index MPB cross-section.

    The bend is represented by a conformal transformed index profile. Since MPB
    geometry objects use piecewise-constant materials, the transformed index is
    approximated by radial x-slices across the simulation window. The straight
    waveguide cross-section remains rectangular, but each radial slice sees a
    slightly different effective refractive index, imitating a circular bend.
    """
    R = float(BEND_RADIUS_UM)
    if R <= SX_UM / 2:
        print(
            f"\n⚠️  Bend radius R={R:g} um is comparable to the simulation half-width "
            f"SX/2={SX_UM/2:g} um. Increase BEND_RADIUS_UM or reduce SX_UM for a safer bend approximation."
        )

    n_slices = max(3, int(BEND_RADIAL_SLICES))
    if n_slices % 2 == 0:
        n_slices += 1
    dx = SX_UM / n_slices
    x_centres = np.linspace(-SX_UM / 2 + dx / 2, SX_UM / 2 - dx / 2, n_slices)

    geometry = []

    core_bottom_y, core_top_y = core_y_bounds_um(thickness_um)
    substrate_height, substrate_center_y = substrate_block_geometry_um(thickness_um)
    top_height = max(0.0, 0.5 * float(SY_UM) - core_bottom_y)
    top_center_y = core_bottom_y + 0.5 * top_height

    # Bottom cladding / substrate, sliced in x.
    if substrate_height > 0:
        for x0 in x_centres:
            geometry.append(mp.Block(
                size=mp.Vector3(dx, substrate_height, mp.inf),
                center=mp.Vector3(float(x0), substrate_center_y, 0),
                material=bend_scaled_medium(n_sub, x0),
            ))

    # Top cladding, also sliced in x so the whole cross-section uses the same
    # transformed-coordinate approximation instead of only bending the core.
    if top_height > 0:
        for x0 in x_centres:
            geometry.append(mp.Block(
                size=mp.Vector3(dx, top_height, mp.inf),
                center=mp.Vector3(float(x0), top_center_y, 0),
                material=bend_scaled_medium(n_top, x0),
            ))

    # Core, sliced only inside the actual waveguide width.
    n_core_slices = max(3, int(np.ceil(width_um / dx)))
    if n_core_slices % 2 == 0:
        n_core_slices += 1
    core_dx = width_um / n_core_slices
    core_x_centres = np.linspace(-width_um / 2 + core_dx / 2, width_um / 2 - core_dx / 2, n_core_slices)
    for x0 in core_x_centres:
        geometry.append(mp.Block(
            size=mp.Vector3(core_dx, thickness_um, mp.inf),
            center=mp.Vector3(float(x0), 0.5 * (core_bottom_y + core_top_y), 0),
            material=bend_scaled_medium(n_core, x0),
        ))

    # default_material is a fallback only; the top and bottom half-spaces are
    # explicitly covered by slices above.
    return mpb.ModeSolver(
        geometry_lattice=mp.Lattice(size=mp.Vector3(SX_UM, SY_UM, 0)),
        geometry=geometry,
        resolution=RESOLUTION,
        num_bands=NUM_SOLVER_BANDS,
        default_material=mp.Medium(index=n_top),
        k_points=[mp.Vector3()],
    )


def build_modesolver(n_core, n_sub, n_top, width_um, thickness_um):
    """Build either the straight or bent/ring-approximation MPB solver."""
    if BEND_WAVEGUIDE_ENABLE:
        return build_bent_modesolver(n_core, n_sub, n_top, width_um, thickness_um)
    return build_straight_modesolver(n_core, n_sub, n_top, width_um, thickness_um)


def compute_core_pol_metrics_from_field(efield, eps, width_um, thickness_um):
    """
    Compute polarization metrics in the waveguide core for one mode.

    Returns
    -------
    dict with:
        frac_ex
        frac_ey
        frac_ez
        frac_ex_over_ey
        angle_deg
    """
    efield = np.squeeze(efield)
    eps = np.squeeze(eps)

    if efield.ndim == 4 and efield.shape[-1] == 3:
        efield = efield[:, :, 0, :]
    elif efield.ndim != 3 or efield.shape[-1] != 3:
        raise ValueError(f"Unexpected E-field array shape: {efield.shape}")

    if eps.ndim == 3:
        eps = eps[:, :, 0]
    elif eps.ndim != 2:
        raise ValueError(f"Unexpected epsilon array shape: {eps.shape}")

    nx, ny = eps.shape

    x = np.linspace(-SX_UM / 2, SX_UM / 2, nx)
    y = np.linspace(-SY_UM / 2, SY_UM / 2, ny)
    xx, yy = np.meshgrid(x, y, indexing="ij")

    core_bottom_y, core_top_y = core_y_bounds_um(thickness_um)
    core_mask = (
        (np.abs(xx) <= width_um / 2.0) &
        (yy >= core_bottom_y) &
        (yy <= core_top_y)
    )

    if not np.any(core_mask):
        return {
            "frac_ex": np.nan,
            "frac_ey": np.nan,
            "frac_ez": np.nan,
            "frac_ex_over_ey": np.nan,
            "angle_deg": np.nan,
        }

    ex = efield[:, :, 0]
    ey = efield[:, :, 1]
    ez = efield[:, :, 2]

    ex_core = ex[core_mask]
    ey_core = ey[core_mask]
    ez_core = ez[core_mask]

    ex_energy = np.sum(np.abs(ex_core) ** 2)
    ey_energy = np.sum(np.abs(ey_core) ** 2)
    ez_energy = np.sum(np.abs(ez_core) ** 2)
    total_energy = ex_energy + ey_energy + ez_energy

    if total_energy <= 1e-30:
        return {
            "frac_ex": 0.0,
            "frac_ey": 0.0,
            "frac_ez": 0.0,
            "frac_ex_over_ey": np.nan,
            "angle_deg": np.nan,
        }

    frac_ex = ex_energy / total_energy
    frac_ey = ey_energy / total_energy
    frac_ez = ez_energy / total_energy

    tiny = 1e-30
    frac_ex_over_ey = frac_ex / max(frac_ey, tiny)

    weights = np.abs(ex_core) ** 2 + np.abs(ey_core) ** 2 + np.abs(ez_core) ** 2
    p = np.sum((ex_core + 1j * ey_core) * weights)
    phi = np.angle(p) if np.abs(p) > 1e-30 else 0.0
    phase = np.exp(-1j * phi)

    exa = ex_core * phase
    eya = ey_core * phase

    ex_mean = np.sum(np.real(exa) * weights) / np.sum(weights)
    ey_mean = np.sum(np.real(eya) * weights) / np.sum(weights)
    angle_deg = np.degrees(np.arctan2(ey_mean, ex_mean))

    return {
        "frac_ex": float(frac_ex),
        "frac_ey": float(frac_ey),
        "frac_ez": float(frac_ez),
        "frac_ex_over_ey": float(frac_ex_over_ey),
        "angle_deg": float(angle_deg),
    }




def _connected_components_binary(mask):
    """
    Count 4-connected components in a boolean 2D mask and return their pixel indices.
    This deliberately avoids scipy.ndimage so the script keeps the same dependencies.
    """
    mask = np.asarray(mask, dtype=bool)
    visited = np.zeros(mask.shape, dtype=bool)
    components = []
    nx, ny = mask.shape

    for i in range(nx):
        for j in range(ny):
            if not mask[i, j] or visited[i, j]:
                continue

            stack = [(i, j)]
            visited[i, j] = True
            pixels = []

            while stack:
                ci, cj = stack.pop()
                pixels.append((ci, cj))

                for ni, nj in ((ci - 1, cj), (ci + 1, cj), (ci, cj - 1), (ci, cj + 1)):
                    if 0 <= ni < nx and 0 <= nj < ny and mask[ni, nj] and not visited[ni, nj]:
                        visited[ni, nj] = True
                        stack.append((ni, nj))

            components.append(pixels)

    return components



def classify_guidance_from_neff(neff, n_sub, n_top=1.0, margin=GUIDED_NEFF_MARGIN):
    """
    Classify whether a solved mode is above or below the surrounding light line.

    The mode is not discarded if it is below the light line. This is diagnostic only:
      - guided: neff >= max(n_sub, n_top) + margin
      - leaky_or_below_light_line: neff is finite but below that threshold
      - unknown: neff is NaN or the cladding index is unavailable

    For asymmetric air/SiO2 cladding, the substrate usually sets the relevant light line.
    """
    if (not np.isfinite(neff)) or (not np.isfinite(n_sub)):
        return {
            "guidance_class": "unknown",
            "is_guided_by_neff": False,
            "neff_minus_clad": np.nan,
            "light_line_neff": np.nan,
        }

    light_line = max(float(n_sub), float(n_top))
    delta = float(neff) - light_line
    guided = bool(delta >= float(margin))

    return {
        "guidance_class": "guided" if guided else "leaky_or_below_light_line",
        "is_guided_by_neff": guided,
        "neff_minus_clad": delta,
        "light_line_neff": light_line,
    }

def compute_core_lobe_metrics_from_field(efield, eps, width_um, thickness_um, pol, threshold_frac=0.25, min_pixels=3):
    """
    Estimate spatial order (00/10/01/other) by counting dominant-component lobes in the core.

    The sweep CSV remains sorted by descending neff. This diagnostic only labels each sorted
    mode as TE00, TE10, TE01, TM00, TM10, TM01, Hybrid, or Unknown.

    Method:
      - choose dominant component from the core polarization fractions: Ex for TE-like, Ey for TM-like
      - align the complex global phase so that the dominant component is mostly real
      - threshold positive and negative high-amplitude regions inside the core
      - count connected lobes and infer whether two lobes are side-by-side in x or stacked in y

    This is intentionally conservative: ambiguous or multi-lobed cases are labelled TE_other/TM_other.
    """
    efield = np.squeeze(efield)
    eps = np.squeeze(eps)

    if efield.ndim == 4 and efield.shape[-1] == 3:
        efield = efield[:, :, 0, :]
    elif efield.ndim != 3 or efield.shape[-1] != 3:
        raise ValueError(f"Unexpected E-field array shape for lobe metrics: {efield.shape}")

    if eps.ndim == 3:
        eps = eps[:, :, 0]
    elif eps.ndim != 2:
        raise ValueError(f"Unexpected epsilon array shape for lobe metrics: {eps.shape}")

    nx, ny = eps.shape
    x = np.linspace(-SX_UM / 2, SX_UM / 2, nx)
    y = np.linspace(-SY_UM / 2, SY_UM / 2, ny)
    xx, yy = np.meshgrid(x, y, indexing="ij")

    core_bottom_y, core_top_y = core_y_bounds_um(thickness_um)
    core_mask = (
        (np.abs(xx) <= width_um / 2.0) &
        (yy >= core_bottom_y) &
        (yy <= core_top_y)
    )

    if not np.any(core_mask):
        return {
            "mode_order_guess": "Unknown",
            "dominant_component_for_lobes": "Unknown",
            "lobe_count_total": np.nan,
            "lobe_count_x": np.nan,
            "lobe_count_y": np.nan,
            "lobe_orientation": "Unknown",
        }

    frac_ex = float(pol.get("frac_ex", np.nan))
    frac_ey = float(pol.get("frac_ey", np.nan))
    if not np.isfinite(frac_ex) or not np.isfinite(frac_ey):
        pol_family = "Unknown"
        comp_name = "Unknown"
        comp = None
    else:
        ratio = frac_ex / max(frac_ey, 1e-30)
        if ratio >= MODE_TYPE_RATIO_THRESHOLD:
            pol_family = "TE"
            comp_name = "Ex"
            comp = efield[:, :, 0]
        elif ratio <= 1.0 / MODE_TYPE_RATIO_THRESHOLD:
            pol_family = "TM"
            comp_name = "Ey"
            comp = efield[:, :, 1]
        else:
            pol_family = "Hybrid"
            # For hybrid modes, still inspect the stronger transverse component.
            if frac_ex >= frac_ey:
                comp_name = "Ex"
                comp = efield[:, :, 0]
            else:
                comp_name = "Ey"
                comp = efield[:, :, 1]

    if comp is None:
        return {
            "mode_order_guess": "Unknown",
            "dominant_component_for_lobes": comp_name,
            "lobe_count_total": np.nan,
            "lobe_count_x": np.nan,
            "lobe_count_y": np.nan,
            "lobe_orientation": "Unknown",
        }

    comp_core = comp[core_mask]
    weights = np.abs(comp_core) ** 2
    if np.max(weights) <= 1e-30:
        return {
            "mode_order_guess": "Unknown",
            "dominant_component_for_lobes": comp_name,
            "lobe_count_total": 0,
            "lobe_count_x": 0,
            "lobe_count_y": 0,
            "lobe_orientation": "Unknown",
        }

    # Align global phase to make the dominant component as real as possible.
    phasor = np.sum(comp_core * weights)
    phase = np.exp(-1j * np.angle(phasor)) if np.abs(phasor) > 1e-30 else 1.0
    real_comp = np.real(comp * phase)

    amp = np.abs(real_comp)
    amp_core = amp[core_mask]
    amp_max = float(np.max(amp_core))
    if amp_max <= 1e-30:
        return {
            "mode_order_guess": "Unknown",
            "dominant_component_for_lobes": comp_name,
            "lobe_count_total": 0,
            "lobe_count_x": 0,
            "lobe_count_y": 0,
            "lobe_orientation": "Unknown",
        }

    threshold = float(threshold_frac) * amp_max
    pos_mask = core_mask & (real_comp > threshold)
    neg_mask = core_mask & (real_comp < -threshold)

    components = []
    for sign_label, sign_mask in (("pos", pos_mask), ("neg", neg_mask)):
        for pix in _connected_components_binary(sign_mask):
            if len(pix) < int(min_pixels):
                continue
            ii = np.array([p[0] for p in pix], dtype=int)
            jj = np.array([p[1] for p in pix], dtype=int)
            component_weight = np.sum(amp[ii, jj] ** 2)
            if component_weight <= 1e-30:
                continue
            cx = float(np.sum(xx[ii, jj] * amp[ii, jj] ** 2) / component_weight)
            cy = float(np.sum(yy[ii, jj] * amp[ii, jj] ** 2) / component_weight)
            components.append({
                "sign": sign_label,
                "pixels": len(pix),
                "weight": float(component_weight),
                "cx": cx,
                "cy": cy,
            })

    components.sort(key=lambda d: d["weight"], reverse=True)

    # Keep lobes that carry non-negligible amplitude compared to the strongest lobe.
    if components:
        strongest = components[0]["weight"]
        components = [c for c in components if c["weight"] >= 0.08 * strongest]

    n_lobes = len(components)
    lobe_x = 0
    lobe_y = 0
    orientation = "Unknown"

    if n_lobes <= 0:
        order = "??"
    elif n_lobes == 1:
        order = "00"
        orientation = "single"
    elif n_lobes == 2:
        dx = abs(components[0]["cx"] - components[1]["cx"])
        dy = abs(components[0]["cy"] - components[1]["cy"])
        if dx >= dy:
            order = "10"
            lobe_x = 1
            lobe_y = 0
            orientation = "x"
        else:
            order = "01"
            lobe_x = 0
            lobe_y = 1
            orientation = "y"
    else:
        # Conservative label for higher-order or ambiguous profiles.
        order = "other"
        xs = np.array([c["cx"] for c in components], dtype=float)
        ys = np.array([c["cy"] for c in components], dtype=float)
        if np.ptp(xs) >= np.ptp(ys):
            orientation = "mostly_x"
            lobe_x = max(n_lobes - 1, 0)
            lobe_y = 0
        else:
            orientation = "mostly_y"
            lobe_x = 0
            lobe_y = max(n_lobes - 1, 0)

    if pol_family in ("TE", "TM"):
        mode_order_guess = f"{pol_family}{order}" if order != "??" else f"{pol_family}_Unknown"
    elif pol_family == "Hybrid":
        mode_order_guess = f"Hybrid_{order}" if order != "??" else "Hybrid_Unknown"
    else:
        mode_order_guess = "Unknown"

    return {
        "mode_order_guess": mode_order_guess,
        "dominant_component_for_lobes": comp_name,
        "lobe_count_total": int(n_lobes),
        "lobe_count_x": int(lobe_x),
        "lobe_count_y": int(lobe_y),
        "lobe_orientation": orientation,
    }

def compute_aeff_um2_from_field(efield, eps, width_um, thickness_um):
    """
    Estimate the nonlinear effective mode area Aeff in um^2.

    The estimate is calculated from the MPB electric-field profile using

        Aeff = ( integral_all eps |E|^2 dA )^2
               / ( integral_core eps^2 |E|^4 dA )

    Why this form?
    - The numerator includes the total modal energy over the full simulation cell.
    - The denominator is restricted to the nonlinear SiN core, because the Kerr
      nonlinearity used later in pyCOMBS is assumed to come mainly from the core.
    - The absolute normalization of the MPB field cancels out, so only the mode
      shape matters.

    Notes:
    - The result is wavelength-dependent: Aeff = Aeff(lambda).
    - Each solved mode gets its own Aeff, just like each mode gets its own neff.
    - For first-order LLE/pyCOMBS testing, use Aeff at the pump wavelength for
      the selected mode branch, e.g. mode_1 at lambda_pump = 1553 nm.
    """
    efield = np.squeeze(efield)
    eps = np.squeeze(eps)

    if efield.ndim == 4 and efield.shape[-1] == 3:
        efield = efield[:, :, 0, :]
    elif efield.ndim != 3 or efield.shape[-1] != 3:
        raise ValueError(f"Unexpected E-field array shape for Aeff: {efield.shape}")

    if eps.ndim == 3:
        eps = eps[:, :, 0]
    elif eps.ndim != 2:
        raise ValueError(f"Unexpected epsilon array shape for Aeff: {eps.shape}")

    ex = efield[:, :, 0]
    ey = efield[:, :, 1]
    ez = efield[:, :, 2]

    E2 = np.abs(ex)**2 + np.abs(ey)**2 + np.abs(ez)**2

    nx, ny = eps.shape

    # Pixel area in um^2.  MPB arrays sample the full computational cell.
    dx_um = SX_UM / nx
    dy_um = SY_UM / ny
    dA_um2 = dx_um * dy_um

    x = np.linspace(-SX_UM / 2, SX_UM / 2, nx)
    y = np.linspace(-SY_UM / 2, SY_UM / 2, ny)
    xx, yy = np.meshgrid(x, y, indexing="ij")

    # Same core mask convention used by the polarization metric:
    # the InGaP core uses the same centred y-bounds as the MPB geometry.
    core_bottom_y, core_top_y = core_y_bounds_um(thickness_um)
    core_mask = (
        (np.abs(xx) <= width_um / 2.0) &
        (yy >= core_bottom_y) &
        (yy <= core_top_y)
    )

    if not np.any(core_mask):
        return np.nan

    numerator = np.sum(eps * E2) * dA_um2
    denominator = np.sum((eps[core_mask]**2) * (E2[core_mask]**2)) * dA_um2

    if (not np.isfinite(numerator)) or (not np.isfinite(denominator)) or denominator <= 0:
        return np.nan

    return float((numerator**2) / denominator)



def field_overlap_vector_from_efield(efield):
    """Return a normalized complex vector for electric-field overlap tracking."""
    try:
        arr = np.squeeze(np.array(efield, dtype=np.complex128))
        if arr.ndim == 4 and arr.shape[-1] == 3:
            arr = arr[:, :, 0, :]
        if arr.ndim != 3 or arr.shape[-1] != 3:
            return None
        vec = np.ravel(arr)
        norm = np.sqrt(np.vdot(vec, vec).real)
        if (not np.isfinite(norm)) or norm <= 0:
            return None
        return vec / norm
    except Exception:
        return None


def field_overlap_score(mode_a, mode_b):
    """Phase-insensitive normalized modal field-overlap score in [0, 1]."""
    va = mode_a.get("_overlap_vec", None) if isinstance(mode_a, dict) else None
    vb = mode_b.get("_overlap_vec", None) if isinstance(mode_b, dict) else None
    if va is None or vb is None:
        return -np.inf
    try:
        score = abs(np.vdot(va, vb)) ** 2
        if not np.isfinite(score):
            return -np.inf
        return float(score)
    except Exception:
        return -np.inf


def _best_overlap_assignment(score_matrix):
    """Return row->col assignments that maximize total overlap score.

    Uses scipy's Hungarian solver when available. For very small mode counts,
    an exhaustive fallback is also cheap and robust.
    """
    scores = np.array(score_matrix, dtype=float)
    if scores.ndim != 2 or scores.size == 0:
        return []

    n_rows, n_cols = scores.shape
    n = min(n_rows, n_cols)

    # Replace non-finite scores by a very poor but finite score so assignment
    # algorithms remain stable.
    safe_scores = np.where(np.isfinite(scores), scores, -1e12)

    if linear_sum_assignment is not None and str(MODE_OVERLAP_TRACK_ASSIGNMENT).lower() == "hungarian":
        row_ind, col_ind = linear_sum_assignment(-safe_scores)
        pairs = [(int(r), int(c), float(scores[r, c])) for r, c in zip(row_ind, col_ind)]
        pairs.sort(key=lambda x: x[0])
        return pairs[:n]

    # Exhaustive fallback. This is perfectly fine for the usual 2-10 mode case.
    import itertools
    best_cols = None
    best_total = -np.inf
    for cols in itertools.permutations(range(n_cols), n):
        total = 0.0
        ok = True
        for r, c in enumerate(cols):
            val = safe_scores[r, c]
            if not np.isfinite(val):
                ok = False
                break
            total += float(val)
        if ok and total > best_total:
            best_total = total
            best_cols = cols

    if best_cols is None:
        return []
    return [(r, int(c), float(scores[r, int(c)])) for r, c in enumerate(best_cols)]


def reorder_modes_with_overlap_tracking(raw_modes, previous_ordered_modes=None, num_modes=NUM_MODES):
    """Reorder modes using full vector-field overlap continuity.

    What this does:
    1. The first wavelength of each geometry uses the existing physical TE/TM
       sorting, because there is no previous wavelength to compare against.
    2. Every later wavelength builds an overlap matrix

           O[i, j] = |<E_previous_mode_i | E_current_raw_band_j>|^2

       using the normalized complex vector field Ex/Ey/Ez over the MPB grid.
    3. A one-to-one global assignment is then chosen across all modes, rather
       than a greedy first-mode/second-mode selection. This prevents two
       previous modes from stealing the same current raw band near crossings.
    4. If the overlap data are missing or unusable, the code falls back to the
       older physical TE/TM sorting instead of silently producing a bad order.

    This is the practical "full-force" tracking layer for the current MPB
    workflow: local neighboring-wavelength field-overlap matching with global
    per-step assignment across all simulated modes.
    """
    first_sorted = reorder_modes_by_physical_identity(raw_modes, num_modes=num_modes)

    if (not OVERLAP_MODE_TRACKING) or previous_ordered_modes is None:
        for m in first_sorted:
            m.setdefault("overlap_tracking_score", np.nan)
            m.setdefault("tracking_method", "initial_physical_sort")
        return first_sorted

    previous = [m for m in previous_ordered_modes[:num_modes] if isinstance(m, dict)]
    candidates = [dict(m) for m in raw_modes]

    if len(previous) == 0 or len(candidates) == 0:
        for m in first_sorted:
            m.setdefault("overlap_tracking_score", np.nan)
            m.setdefault("tracking_method", "fallback_physical_sort_no_previous_or_candidates")
        return first_sorted

    # Only use previous/current modes that actually have field vectors.
    usable_previous = []
    for i, m in enumerate(previous[:num_modes]):
        if m.get("_overlap_vec", None) is not None:
            usable_previous.append((i, m))

    usable_candidates = []
    for j, m in enumerate(candidates):
        if m.get("_overlap_vec", None) is not None:
            usable_candidates.append((j, m))

    if len(usable_previous) == 0 or len(usable_candidates) == 0:
        for m in first_sorted:
            m.setdefault("overlap_tracking_score", np.nan)
            m.setdefault("tracking_method", "fallback_physical_sort_missing_overlap_vectors")
        return first_sorted

    score_matrix = np.full((len(usable_previous), len(usable_candidates)), -np.inf, dtype=float)
    for rr, (_, prev_mode) in enumerate(usable_previous):
        for cc, (_, cand_mode) in enumerate(usable_candidates):
            score_matrix[rr, cc] = field_overlap_score(prev_mode, cand_mode)

    assignments = _best_overlap_assignment(score_matrix)
    if not assignments:
        for m in first_sorted:
            m.setdefault("overlap_tracking_score", np.nan)
            m.setdefault("tracking_method", "fallback_physical_sort_no_assignment")
        return first_sorted

    # Convert assignment into the user-facing ordered list. We preserve the
    # previous user mode index: previous mode 1 maps to the best current raw band
    # for mode 1, previous mode 2 maps to the best current raw band for mode 2, etc.
    ordered_slots = [None] * num_modes
    used_candidate_indices = set()
    valid_scores = []

    for r, c, score in assignments:
        prev_user_index = usable_previous[r][0]
        raw_candidate_index = usable_candidates[c][0]
        if prev_user_index >= num_modes or raw_candidate_index in used_candidate_indices:
            continue

        chosen = dict(candidates[raw_candidate_index])
        chosen["overlap_tracking_score"] = float(score) if np.isfinite(score) else np.nan
        chosen["tracking_method"] = "field_overlap_global_assignment"
        ordered_slots[prev_user_index] = chosen
        used_candidate_indices.add(raw_candidate_index)
        if np.isfinite(score):
            valid_scores.append(float(score))

    min_valid_score = min(valid_scores) if valid_scores else -np.inf
    if (not MODE_OVERLAP_TRACK_ALWAYS_USE_OVERLAP_IF_AVAILABLE) and min_valid_score < MODE_OVERLAP_TRACK_MIN_SCORE:
        if MODE_OVERLAP_TRACK_PRINT_LOW_SCORE_WARNINGS:
            print(f"\n⚠️  Low overlap score ({min_valid_score:.3g}); using physical sorting fallback.")
        for m in first_sorted:
            m.setdefault("overlap_tracking_score", np.nan)
            m.setdefault("tracking_method", "fallback_physical_sort_low_overlap")
        return first_sorted

    # Fill any unassigned user slots with remaining candidates sorted by the
    # physical sorter, while avoiding candidates already used by overlap.
    remaining = [m for j, m in enumerate(candidates) if j not in used_candidate_indices]
    remaining_sorted = reorder_modes_by_physical_identity(remaining, num_modes=max(num_modes, len(remaining)))
    remaining_sorted = [m for m in remaining_sorted if isinstance(m, dict) and np.isfinite(m.get("neff", np.nan))]

    for i in range(num_modes):
        if ordered_slots[i] is None:
            if remaining_sorted:
                fill = dict(remaining_sorted.pop(0))
                fill.setdefault("overlap_tracking_score", np.nan)
                fill["tracking_method"] = "physical_sort_fill_unassigned_after_overlap"
                ordered_slots[i] = fill
            else:
                nan_mode = make_nan_mode()
                nan_mode["overlap_tracking_score"] = np.nan
                nan_mode["tracking_method"] = "nan_fill_after_overlap"
                ordered_slots[i] = nan_mode

    return ordered_slots[:num_modes]

def robust_find_kz_vals(ms, freq, n_core, n_sub, n_top, num_modes):
    """
    Solve each MPB band individually with broader/adaptive brackets.

    Important fix:
    mpb.ModeSolver.find_k expects:
        find_k(parity, omega, band_min, band_max, direction,
               tol, kmag_guess, kmag_min, kmag_max)

    The previous version accidentally passed 0.01 as kmag_min and shifted
    the intended kmin into an extra final argument. That made every find_k()
    call fail silently and produced all-NaN neff columns.
    """
    n_floor = max(float(n_sub), float(n_top))
    raw_kz = []

    bracket_trials = [
        (max(1e-6, 0.98 * n_floor * freq), 0.5 * (n_core + n_floor) * freq, 1.02 * n_core * freq),
        (max(1e-6, 0.90 * n_floor * freq), 0.5 * (n_core + n_floor) * freq, 1.08 * n_core * freq),
        (max(1e-6, 0.75 * n_floor * freq), 0.5 * (n_core + n_floor) * freq, 1.20 * n_core * freq),
    ]

    for band in range(1, num_modes + 1):
        kz_band = np.nan
        for kmin, kguess, kmax in bracket_trials:
            try:
                kguess_use = min(max(kguess, kmin + 1e-6), kmax - 1e-6)
                with suppress_stdout_stderr():
                    kz = ms.find_k(
                        mp.NO_PARITY,
                        freq,
                        band,
                        band,
                        mp.Vector3(0, 0, 1),
                        1e-4,
                        kguess_use,
                        kmin,
                        kmax,
                    )
                if len(kz) >= 1 and np.isfinite(kz[0]):
                    kz_band = float(kz[0])
                    break
            except Exception:
                continue

        raw_kz.append(kz_band)

    return raw_kz

def solve_modes_with_pol_metrics(wavelength_um, n_core, n_sub, n_top, width_um, thickness_um, previous_modes_for_tracking=None):
    """
    Solve one geometry/wavelength point once, and return neff + polarization
    metrics for all modes.  If previous_modes_for_tracking is supplied, the
    returned user-facing modes are continuity-tracked by electric-field overlap.
    """
    freq = 1.0 / wavelength_um
    ms = build_modesolver(n_core, n_sub, n_top, width_um, thickness_um)

    kz_vals = robust_find_kz_vals(ms, freq, n_core, n_sub, n_top, NUM_SOLVER_BANDS)

    with suppress_stdout_stderr():
        eps = np.array(ms.get_epsilon(), dtype=float)

    out = []

    for mode_index in range(1, NUM_SOLVER_BANDS + 1):
        neff = np.nan
        if len(kz_vals) >= mode_index:
            neff = float(kz_vals[mode_index - 1] / freq)

        with suppress_stdout_stderr():
            efield = np.array(ms.get_efield(mode_index), dtype=np.complex128)

        overlap_vec = field_overlap_vector_from_efield(efield)

        pol = compute_core_pol_metrics_from_field(
            efield=efield,
            eps=eps,
            width_um=width_um,
            thickness_um=thickness_um,
        )

        lobe = compute_core_lobe_metrics_from_field(
            efield=efield,
            eps=eps,
            width_um=width_um,
            thickness_um=thickness_um,
            pol=pol,
        )

        aeff_um2 = compute_aeff_um2_from_field(
            efield=efield,
            eps=eps,
            width_um=width_um,
            thickness_um=thickness_um,
        )

        guidance = classify_guidance_from_neff(neff, n_sub, n_top=n_top)

        out.append({
            "raw_mpb_band": mode_index,
            "neff": neff,
            "Aeff_um2": aeff_um2,
            "guidance_class": guidance["guidance_class"],
            "is_guided_by_neff": guidance["is_guided_by_neff"],
            "neff_minus_clad": guidance["neff_minus_clad"],
            "light_line_neff": guidance["light_line_neff"],
            "mode_order_guess": lobe["mode_order_guess"],
            "dominant_component_for_lobes": lobe["dominant_component_for_lobes"],
            "lobe_count_total": lobe["lobe_count_total"],
            "lobe_count_x": lobe["lobe_count_x"],
            "lobe_count_y": lobe["lobe_count_y"],
            "lobe_orientation": lobe["lobe_orientation"],
            "frac_ex": pol["frac_ex"],
            "frac_ey": pol["frac_ey"],
            "frac_ez": pol["frac_ez"],
            "frac_ex_over_ey": pol["frac_ex_over_ey"],
            "angle_deg": pol["angle_deg"],
            "_overlap_vec": overlap_vec,
        })

    return reorder_modes_with_overlap_tracking(
        out,
        previous_ordered_modes=previous_modes_for_tracking,
        num_modes=NUM_MODES,
    )


def solve_mode_with_field(wavelength_um, n_core, n_sub, n_top, width_um, thickness_um, mode_index):
    """
    Returns field data for the user-facing physically sorted mode index:
    mode 1 = TE-like branch
    mode 2 = TM-like branch
    mode 3+ = remaining branches sorted by neff
    """
    freq = 1.0 / wavelength_um
    ms = build_modesolver(n_core, n_sub, n_top, width_um, thickness_um)

    kz_vals = robust_find_kz_vals(ms, freq, n_core, n_sub, n_top, NUM_SOLVER_BANDS)

    with suppress_stdout_stderr():
        eps = np.array(ms.get_epsilon(), dtype=float)

    raw_modes = []
    for raw_mpb_band in range(1, NUM_SOLVER_BANDS + 1):
        neff = np.nan
        if len(kz_vals) >= raw_mpb_band:
            neff = float(kz_vals[raw_mpb_band - 1] / freq)

        with suppress_stdout_stderr():
            efield_for_pol = np.array(ms.get_efield(raw_mpb_band), dtype=np.complex128)

        pol = compute_core_pol_metrics_from_field(
            efield=efield_for_pol,
            eps=eps,
            width_um=width_um,
            thickness_um=thickness_um,
        )

        lobe = compute_core_lobe_metrics_from_field(
            efield=efield_for_pol,
            eps=eps,
            width_um=width_um,
            thickness_um=thickness_um,
            pol=pol,
        )

        aeff_um2 = compute_aeff_um2_from_field(
            efield=efield_for_pol,
            eps=eps,
            width_um=width_um,
            thickness_um=thickness_um,
        )

        guidance = classify_guidance_from_neff(neff, n_sub, n_top=n_top)

        raw_modes.append({
            "raw_mpb_band": raw_mpb_band,
            "neff": neff,
            "Aeff_um2": aeff_um2,
            "guidance_class": guidance["guidance_class"],
            "is_guided_by_neff": guidance["is_guided_by_neff"],
            "neff_minus_clad": guidance["neff_minus_clad"],
            "light_line_neff": guidance["light_line_neff"],
            "mode_order_guess": lobe["mode_order_guess"],
            "dominant_component_for_lobes": lobe["dominant_component_for_lobes"],
            "lobe_count_total": lobe["lobe_count_total"],
            "lobe_count_x": lobe["lobe_count_x"],
            "lobe_count_y": lobe["lobe_count_y"],
            "lobe_orientation": lobe["lobe_orientation"],
            "frac_ex": pol["frac_ex"],
            "frac_ey": pol["frac_ey"],
            "frac_ez": pol["frac_ez"],
            "frac_ex_over_ey": pol["frac_ex_over_ey"],
            "angle_deg": pol["angle_deg"],
        })

    raw_modes = reorder_modes_by_physical_identity(raw_modes, num_modes=NUM_MODES)

    if mode_index < 1 or mode_index > len(raw_modes):
        raise ValueError(f"Requested sorted mode {mode_index}, but only {len(raw_modes)} modes exist")

    chosen = raw_modes[mode_index - 1]
    raw_mpb_band = chosen["raw_mpb_band"]
    neff = chosen["neff"]

    if not np.isfinite(raw_mpb_band):
        raise ValueError(f"Requested mode {mode_index}, but no finite MPB band was found")

    raw_mpb_band = int(raw_mpb_band)

    with suppress_stdout_stderr():
        efield = np.array(ms.get_efield(raw_mpb_band), dtype=np.complex128)

    efield = np.squeeze(efield)
    eps = np.squeeze(eps)

    if efield.ndim == 4 and efield.shape[-1] == 3:
        efield = efield[:, :, 0, :]
    elif efield.ndim != 3 or efield.shape[-1] != 3:
        raise ValueError(f"Unexpected E-field array shape: {efield.shape}")

    if eps.ndim == 3:
        eps = eps[:, :, 0]
    elif eps.ndim != 2:
        raise ValueError(f"Unexpected epsilon array shape: {eps.shape}")

    ex = efield[:, :, 0]
    ey = efield[:, :, 1]
    ez = efield[:, :, 2]

    intensity = np.sqrt(np.abs(ex) ** 2 + np.abs(ey) ** 2 + np.abs(ez) ** 2)
    vx = np.real(ex)
    vy = np.real(ey)

    max_intensity = float(np.max(intensity)) if intensity.size else 0.0
    if max_intensity > 0:
        intensity = intensity / max_intensity

    vec_norm = np.sqrt(vx ** 2 + vy ** 2)
    good = vec_norm > 1e-12
    vx_unit = np.zeros_like(vx)
    vy_unit = np.zeros_like(vy)
    vx_unit[good] = vx[good] / vec_norm[good]
    vy_unit[good] = vy[good] / vec_norm[good]

    pol = compute_core_pol_metrics_from_field(
        efield=efield,
        eps=eps,
        width_um=width_um,
        thickness_um=thickness_um,
    )

    lobe = compute_core_lobe_metrics_from_field(
        efield=efield,
        eps=eps,
        width_um=width_um,
        thickness_um=thickness_um,
        pol=pol,
    )

    aeff_um2 = compute_aeff_um2_from_field(
        efield=efield,
        eps=eps,
        width_um=width_um,
        thickness_um=thickness_um,
    )

    guidance = classify_guidance_from_neff(neff, n_sub)

    return {
        "epsilon": eps.T,
        "intensity": intensity.T,
        "vx": vx_unit.T,
        "vy": vy_unit.T,
        "neff": neff,
        "Aeff_um2": aeff_um2,
        "raw_mpb_band": raw_mpb_band,
        "guidance_class": guidance["guidance_class"],
        "is_guided_by_neff": guidance["is_guided_by_neff"],
        "neff_minus_clad": guidance["neff_minus_clad"],
        "light_line_neff": guidance["light_line_neff"],
        "mode_order_guess": lobe["mode_order_guess"],
        "dominant_component_for_lobes": lobe["dominant_component_for_lobes"],
        "lobe_count_total": lobe["lobe_count_total"],
        "lobe_count_x": lobe["lobe_count_x"],
        "lobe_count_y": lobe["lobe_count_y"],
        "lobe_orientation": lobe["lobe_orientation"],
        "angle_deg_core": pol["angle_deg"],
        "frac_ex_core": pol["frac_ex"],
        "frac_ey_core": pol["frac_ey"],
        "frac_ez_core": pol["frac_ez"],
        "frac_ex_over_ey_core": pol["frac_ex_over_ey"],
    }



def smooth_repeated(y, window, order, passes):
    """
    Standard v2 beta2 smoother: repeated Savitzky-Golay filtering.

    passes = 0 keeps the data unchanged.
    passes = 1 smooths once.
    passes = 2 smooths twice, etc.
    """
    y_smooth = np.asarray(y, dtype=float).copy()

    if passes <= 0:
        return y_smooth

    window = int(window)
    order = int(order)

    if window % 2 == 0:
        window += 1

    if window > len(y_smooth):
        window = len(y_smooth) if len(y_smooth) % 2 == 1 else len(y_smooth) - 1

    if window <= order or window < 3:
        return y_smooth

    for _ in range(int(passes)):
        y_smooth = savgol_filter(y_smooth, window, order)

    return y_smooth


def _safe_savgol_for_beta2(y, window, polyorder):
    """Backward-compatible wrapper around the standard smoother."""
    return smooth_repeated(y, window=window, order=polyorder, passes=1)


def _repeated_smoothing_for_beta2(y, layers, repeats_per_layer, window, polyorder):
    """Backward-compatible wrapper. Total passes = layers * repeats_per_layer."""
    return smooth_repeated(
        y,
        window=window,
        order=polyorder,
        passes=int(layers) * int(repeats_per_layer),
    )


def _freq_thz_from_wavelength_nm(wvl_nm):
    return 299_792_458.0 / (np.asarray(wvl_nm, dtype=float) * 1e-9) / 1e12


def _interpolate_zero(x0, y0, x1, y1):
    if y1 == y0:
        return 0.5 * (x0 + x1)
    return x0 - y0 * (x1 - x0) / (y1 - y0)


def _slope_direction_for_beta2(y0, y1):
    """Direction of beta2 crossing as wavelength increases."""
    if y0 > 0 and y1 < 0:
        return "decreasing"  # + -> -
    if y0 < 0 and y1 > 0:
        return "increasing"  # - -> +
    if y1 > y0:
        return "increasing"
    return "decreasing"


def _make_short_beta2_output_base(input_csv, tag):
    stem = Path(input_csv).stem
    for marker in ["_B2-", "-B2-"]:
        if marker in stem:
            stem = stem.split(marker)[0]
    if len(stem) > 90:
        parts = stem.split("_")
        keep = []
        for part in parts:
            if any(k in part.lower() for k in ["sin", "sio2", "air", "gap", "sin", "algaas", "pairs", "thi", "wid", "mod", "res"]):
                keep.append(part)
        stem = "_".join(keep) if keep else stem[:90]
    return f"{stem}_{tag}"


def is_guided_value(value):
    """Robustly convert CSV guided/leaky flags to boolean guided=True/False."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    s = str(value).strip().lower()
    return s in {"true", "1", "yes", "y", "guided"}


def guided_mask_for_mode(g, mode_index):
    """
    Return a boolean mask selecting only non-leaky points for a sorted mode.

    Priority:
    1. is_guided_by_neff_mode_N, written during the sweep.
    2. guidance_class_mode_N, if available.
    3. If neither exists, keep all finite beta points to preserve old behaviour.
    """
    flag_col = f"is_guided_by_neff_mode_{mode_index}"
    class_col = f"guidance_class_mode_{mode_index}"

    if flag_col in g.columns:
        return g[flag_col].map(is_guided_value).to_numpy(dtype=bool)

    if class_col in g.columns:
        cls = g[class_col].astype(str).str.lower()
        return cls.str.contains("guided", na=False).to_numpy(dtype=bool) & ~cls.str.contains("leaky|unguided|unknown", na=False).to_numpy(dtype=bool)

    return np.ones(len(g), dtype=bool)


def compute_beta2_for_group_from_sweep(g, mode_index=1):
    """
    Compute beta2 for one geometry and one mode using the v2std_beta2_raw+smo.py standard.

    Leaky-mode protection:
    - points flagged as leaky / not guided by the already-existing mode sorting are removed
      before beta, beta1 and beta2 are calculated.
    - removed-point counts are carried into the output CSV and plotted as annotations.
    """
    beta_col = f"beta_mode_{mode_index}_rad_per_m"
    if beta_col not in g.columns:
        return pd.DataFrame()

    gg0 = g.copy().sort_values("frequency_THz").reset_index(drop=True)
    total_points_before = len(gg0)

    guided_mask = guided_mask_for_mode(gg0, mode_index)
    finite_basic = (
        np.isfinite(gg0["omega_rad_s"].to_numpy(dtype=float))
        & np.isfinite(gg0["wavelength_um"].to_numpy(dtype=float))
        & np.isfinite(gg0[beta_col].to_numpy(dtype=float))
    )
    if BETA2_ANALYSIS_USE_GUIDED_POINTS_ONLY:
        valid = finite_basic & guided_mask
        leaky_points_removed = int(np.sum(finite_basic & ~guided_mask))
    else:
        valid = finite_basic
        leaky_points_removed = 0
    invalid_points_removed = int(total_points_before - np.sum(finite_basic))
    total_points_after = int(np.sum(valid))

    gg = gg0.loc[valid].copy().reset_index(drop=True)
    if gg.empty:
        return pd.DataFrame()

    omega = gg["omega_rad_s"].to_numpy(dtype=float)
    wavelength = gg["wavelength_um"].to_numpy(dtype=float)
    beta_raw = gg[beta_col].to_numpy(dtype=float)

    min_required_points = max(beta_smooth_window, beta1_smooth_window, beta2_smooth_window)
    if len(gg) < min_required_points:
        return pd.DataFrame()

    # RAW REFERENCE: raw beta -> raw beta1 -> raw beta2, no smoothing.
    beta1_raw_no_treatment = np.gradient(beta_raw, omega)
    beta2_raw_no_treatment = np.gradient(beta1_raw_no_treatment, omega)
    beta2_raw_no_treatment_ps2_per_km = beta2_raw_no_treatment * 1e24

    # STEP 1: smooth beta before calculating beta1.
    beta_for_beta1 = smooth_repeated(
        beta_raw,
        beta_smooth_window,
        beta_poly_order,
        beta_smooth_passes,
    )

    # STEP 2: calculate beta1, then optionally smooth beta1.
    beta1_raw = np.gradient(beta_for_beta1, omega)
    beta1_for_beta2 = smooth_repeated(
        beta1_raw,
        beta1_smooth_window,
        beta1_poly_order,
        beta1_smooth_passes,
    )

    # STEP 3: calculate beta2, then optionally smooth beta2 for plotting.
    beta2_raw = np.gradient(beta1_for_beta2, omega)
    beta2_raw_ps2_per_km = beta2_raw * 1e24
    beta2_plot_ps2_per_km = smooth_repeated(
        beta2_raw_ps2_per_km,
        beta2_smooth_window,
        beta2_poly_order,
        beta2_smooth_passes,
    )

    out = pd.DataFrame({
        "width_nm": gg["width_nm"].to_numpy(dtype=float),
        "thickness_nm": gg["thickness_nm"].to_numpy(dtype=float),
        "frequency_THz": gg["frequency_THz"].to_numpy(dtype=float),
        "frequency_thz": gg["frequency_THz"].to_numpy(dtype=float),
        "omega_rad_s": omega,
        "wavelength_um": wavelength,
        "wavelength_nm": wavelength * 1000.0,
        "mode_index_for_beta2": int(mode_index),
        "beta_raw_rad_per_m": beta_raw,
        "beta_input_rad_per_m": beta_raw,
        "beta1_raw_no_treatment_s_per_m": beta1_raw_no_treatment,
        "beta2_raw_no_treatment_s2_per_m": beta2_raw_no_treatment,
        "beta2_raw_no_treatment_ps2_per_km": beta2_raw_no_treatment_ps2_per_km,
        "beta2_raw_no_treatment_ps2_per_m": beta2_raw_no_treatment_ps2_per_km,
        "beta_for_beta1_rad_per_m": beta_for_beta1,
        "beta1_raw_s_per_m": beta1_raw,
        "beta1_for_beta2_s_per_m": beta1_for_beta2,
        "beta2_raw_s2_per_m": beta2_raw,
        "beta2_raw_ps2_per_km": beta2_raw_ps2_per_km,
        "beta2_plot_ps2_per_km": beta2_plot_ps2_per_km,
        "beta2_raw_ps2_per_m": beta2_raw_ps2_per_km,
        "beta2_smoothed_ps2_per_m": beta2_plot_ps2_per_km,
        "points_before_leaky_filter": total_points_before,
        "points_after_leaky_filter": total_points_after,
        "leaky_points_removed": leaky_points_removed,
        "invalid_points_removed": invalid_points_removed,
        "leaky_fraction_removed": (leaky_points_removed / total_points_before) if total_points_before else 0.0,
        # Columns kept for the existing octave-span analysis.
        "beta2_s2_per_m": beta2_plot_ps2_per_km * 1e-24,
        "beta2_raw_standard_s2_per_m": beta2_raw_ps2_per_km * 1e-24,
    })

    return out

def find_zdws_for_beta2_curve(g):
    """Find beta2 zero-dispersion wavelength crossings in wavelength order."""
    gg = g.copy().sort_values("wavelength_nm").reset_index(drop=True)
    wvl = gg["wavelength_nm"].to_numpy(dtype=float)
    frq = gg["frequency_thz"].to_numpy(dtype=float)
    b2 = gg["beta2_s2_per_m"].to_numpy(dtype=float)
    zdws = []

    for i in range(len(gg) - 1):
        y0, y1 = b2[i], b2[i + 1]
        if not np.isfinite(y0) or not np.isfinite(y1):
            continue
        if y0 == 0.0:
            z_wvl = wvl[i]
            z_frq = frq[i]
            direction = "flat"
        elif y0 * y1 < 0.0:
            z_wvl = _interpolate_zero(wvl[i], y0, wvl[i + 1], y1)
            z_frq = _freq_thz_from_wavelength_nm(np.array([z_wvl]))[0]
            direction = _slope_direction_for_beta2(y0, y1)
        else:
            continue
        zdws.append({
            "index_left": i,
            "wvl_nm": float(z_wvl),
            "frq_thz": float(z_frq),
            "direction": direction,
            "beta2_left": float(y0),
            "beta2_right": float(y1),
        })
    return zdws


def anomalous_windows_from_beta2_zdws(zdws):
    """A valid anomalous window is decreasing ZDW followed immediately by increasing ZDW."""
    windows = []
    for i in range(len(zdws) - 1):
        z0 = zdws[i]
        z1 = zdws[i + 1]
        if z0["direction"] != "decreasing":
            continue
        if z1["direction"] != "increasing":
            continue

        wvl_min = min(float(z0["wvl_nm"]), float(z1["wvl_nm"]))
        wvl_max = max(float(z0["wvl_nm"]), float(z1["wvl_nm"]))
        frq_min = min(float(z0["frq_thz"]), float(z1["frq_thz"]))
        frq_max = max(float(z0["frq_thz"]), float(z1["frq_thz"]))
        octave_ratio = frq_max / frq_min if frq_min > 0 else np.nan

        windows.append({
            "wvl_zdw_lower_nm": wvl_min,
            "wvl_zdw_higher_nm": wvl_max,
            "wvl_zdw_span_nm": wvl_max - wvl_min,
            "frq_zdw_lower_thz": frq_min,
            "frq_zdw_higher_thz": frq_max,
            "frq_zdw_span_thz": frq_max - frq_min,
            "octave_ratio": octave_ratio,
            "is_octave_spanning": bool(octave_ratio >= 2.0),
            "left_direction": z0["direction"],
            "right_direction": z1["direction"],
        })
    return windows


def summarize_other_beta2_windows(windows, chosen_idx):
    others = [w for i, w in enumerate(windows) if chosen_idx is None or i != chosen_idx]

    def join(fmt_func):
        return "; ".join(fmt_func(w) for w in others)

    return {
        "other_anomalous_windows_count": len(others),
        "other_windows_wvl_nm": join(lambda w: f"{w['wvl_zdw_lower_nm']:.3f}-{w['wvl_zdw_higher_nm']:.3f}"),
        "other_windows_frq_thz": join(lambda w: f"{w['frq_zdw_lower_thz']:.3f}-{w['frq_zdw_higher_thz']:.3f}"),
        "other_windows_octave_ratio": join(lambda w: f"{w['octave_ratio']:.6g}"),
        "other_windows_is_octave_spanning": join(lambda w: str(bool(w["is_octave_spanning"]))),
    }


def _open_anomalous_window_from_beta2_curve(gg, zdws):
    """
    Detect an anomalous region that touches one edge of the simulated wavelength range.

    The closed-window logic requires a decreasing ZDW followed by an increasing ZDW.
    That is correct for a finite anomalous span, but it hides useful information when
    beta2 crosses from normal to anomalous and then stays anomalous until the end of
    the simulated range. In that case, the lower-wavelength ZDW is real and should be
    reported, even though the octave ratio is undefined because the opposite edge is
    outside the sweep.
    """
    if len(gg) == 0:
        return None

    b2 = gg["beta2_s2_per_m"].to_numpy(dtype=float)
    finite = np.isfinite(b2)
    if not np.any(finite):
        return None

    first_beta2 = float(b2[np.where(finite)[0][0]])
    last_beta2 = float(b2[np.where(finite)[0][-1]])

    # Normal -> anomalous as wavelength increases, then still anomalous at
    # the longest wavelength. This is the case that caused 600x800 and
    # 600x900 to lose their lower ZDW in the octave-span CSV.
    decreasing_zdws = [z for z in zdws if z.get("direction") == "decreasing"]
    if decreasing_zdws and last_beta2 < 0.0:
        z = decreasing_zdws[-1]
        return {
            "open_anomalous_window": True,
            "open_window_type": "open_to_higher_wavelength",
            "open_window_reason": "decreasing_zdw_found_but_no_later_increasing_zdw_before_sweep_end",
            "wvl_zdw_lower_nm": float(z["wvl_nm"]),
            "wvl_zdw_higher_nm": np.nan,
            "wvl_zdw_span_nm": np.nan,
            # Frequency columns are lower/higher by frequency, not by wavelength.
            # A lower-wavelength ZDW is the high-frequency edge of the window.
            "frq_zdw_lower_thz": np.nan,
            "frq_zdw_higher_thz": float(z["frq_thz"]),
            "frq_zdw_span_thz": np.nan,
        }

    # Anomalous at the shortest wavelength, then anomalous -> normal later.
    # The missing edge is below the simulated wavelength range.
    increasing_zdws = [z for z in zdws if z.get("direction") == "increasing"]
    if increasing_zdws and first_beta2 < 0.0:
        z = increasing_zdws[0]
        return {
            "open_anomalous_window": True,
            "open_window_type": "open_to_lower_wavelength",
            "open_window_reason": "increasing_zdw_found_but_curve_is_already_anomalous_at_sweep_start",
            "wvl_zdw_lower_nm": np.nan,
            "wvl_zdw_higher_nm": float(z["wvl_nm"]),
            "wvl_zdw_span_nm": np.nan,
            "frq_zdw_lower_thz": float(z["frq_thz"]),
            "frq_zdw_higher_thz": np.nan,
            "frq_zdw_span_thz": np.nan,
        }

    return None


def analyze_beta2_curve_octave_span(g):
    gg = g.copy().sort_values("wavelength_nm").reset_index(drop=True)
    thi = float(gg["thickness_nm"].iloc[0])
    wid = float(gg["width_nm"].iloc[0])
    mode_index = int(gg["mode_index_for_beta2"].iloc[0]) if "mode_index_for_beta2" in gg.columns else int(beta2_mode_indices_to_process()[0])
    zdws = find_zdws_for_beta2_curve(gg)
    windows = anomalous_windows_from_beta2_zdws(zdws)

    chosen_idx = None
    chosen = None
    if windows:
        spans = np.array([float(w["frq_zdw_span_thz"]) for w in windows])
        chosen_idx = int(np.nanargmax(spans))
        chosen = windows[chosen_idx]

    open_window = None if chosen is not None else _open_anomalous_window_from_beta2_curve(gg, zdws)

    if chosen is not None:
        local = gg[
            (gg["wavelength_nm"] >= float(chosen["wvl_zdw_lower_nm"]))
            & (gg["wavelength_nm"] <= float(chosen["wvl_zdw_higher_nm"]))
        ].copy()
        if local.empty:
            local = gg.copy()
    elif open_window is not None:
        if open_window["open_window_type"] == "open_to_higher_wavelength":
            local = gg[gg["wavelength_nm"] >= float(open_window["wvl_zdw_lower_nm"])].copy()
        elif open_window["open_window_type"] == "open_to_lower_wavelength":
            local = gg[gg["wavelength_nm"] <= float(open_window["wvl_zdw_higher_nm"])].copy()
        else:
            local = gg.copy()
        if local.empty:
            local = gg.copy()
    else:
        local = gg.copy()

    idx_min = local["beta2_s2_per_m"].idxmin()
    min_row = gg.loc[idx_min]

    row = {
        "thickness_nm": thi,
        "width_nm": wid,
        "mode_index_for_beta2": mode_index,
        "is_octave_spanning": False,
        "octave_ratio": np.nan,
        "wvl_zdw_lower_nm": np.nan,
        "wvl_min_beta2_nm": float(min_row["wavelength_nm"]),
        "wvl_zdw_higher_nm": np.nan,
        "wvl_zdw_span_nm": np.nan,
        "frq_zdw_lower_thz": np.nan,
        "frq_min_beta2_thz": float(min_row["frequency_thz"]),
        "frq_zdw_higher_thz": np.nan,
        "frq_zdw_span_thz": np.nan,
        "beta2_min_s2_per_m": float(min_row["beta2_s2_per_m"]),
        "beta2_min_ps2_per_km": float(min_row["beta2_plot_ps2_per_km"]),
        "zdw_count_total": len(zdws),
        "valid_anomalous_windows_count": len(windows),
        "open_anomalous_window": False,
        "open_window_type": "none",
        "open_window_reason": "",
        "chosen_window_rule": "largest_frequency_span_closed_window_else_report_open_edge",
    }

    if chosen is not None:
        row.update({
            "is_octave_spanning": bool(chosen["is_octave_spanning"]),
            "octave_ratio": float(chosen["octave_ratio"]),
            "wvl_zdw_lower_nm": float(chosen["wvl_zdw_lower_nm"]),
            "wvl_zdw_higher_nm": float(chosen["wvl_zdw_higher_nm"]),
            "wvl_zdw_span_nm": float(chosen["wvl_zdw_span_nm"]),
            "frq_zdw_lower_thz": float(chosen["frq_zdw_lower_thz"]),
            "frq_zdw_higher_thz": float(chosen["frq_zdw_higher_thz"]),
            "frq_zdw_span_thz": float(chosen["frq_zdw_span_thz"]),
        })
    elif open_window is not None:
        # Report the known ZDW edge but keep octave_ratio/span undefined because
        # the opposite edge is outside the simulated range or absent.
        row.update(open_window)

    row.update(summarize_other_beta2_windows(windows, chosen_idx))
    return row


def make_beta2_octave_summary(beta2_df):
    rows = []
    group_cols = ["thickness_nm", "width_nm"]
    if "mode_index_for_beta2" in beta2_df.columns:
        group_cols.append("mode_index_for_beta2")
    for _keys, g in beta2_df.groupby(group_cols, sort=True):
        if len(g) < 5:
            continue
        rows.append(analyze_beta2_curve_octave_span(g))
    out = pd.DataFrame(rows)
    if out.empty:
        return out

    ordered = [
        "thickness_nm", "width_nm", "mode_index_for_beta2", "is_octave_spanning", "octave_ratio",
        "wvl_zdw_lower_nm", "wvl_min_beta2_nm", "wvl_zdw_higher_nm", "wvl_zdw_span_nm",
        "frq_zdw_lower_thz", "frq_min_beta2_thz", "frq_zdw_higher_thz", "frq_zdw_span_thz",
        "beta2_min_s2_per_m", "beta2_min_ps2_per_km",
        "zdw_count_total", "valid_anomalous_windows_count",
        "open_anomalous_window", "open_window_type", "open_window_reason",
        "chosen_window_rule",
        "other_anomalous_windows_count", "other_windows_wvl_nm", "other_windows_frq_thz",
        "other_windows_octave_ratio", "other_windows_is_octave_spanning",
    ]
    existing = [c for c in ordered if c in out.columns]
    remaining = [c for c in out.columns if c not in existing]
    sort_cols = [c for c in ["thickness_nm", "width_nm", "mode_index_for_beta2"] if c in out.columns]
    return out[existing + remaining].sort_values(sort_cols).reset_index(drop=True)


def write_beta2_csv_with_report(beta2_path, beta2_df, source_csv_name):
    header_lines = [
        "# Generated by integrated beta2 post-processing inside MPB sweep script",
        "# Beta2 calculation/plotting standard imported from v2std_beta2_raw+smo.py",
        f"# source_results_csv={source_csv_name}",
        f"# beta2_mode_index={BETA2_MODE_INDEX}",
        f"# beta2_modes_processed={beta2_mode_indices_to_process()}",
        f"# beta2_tag={BETA2_TAG}",
        f"# beta_smooth_passes={beta_smooth_passes}",
        f"# beta_smooth_window={beta_smooth_window}",
        f"# beta_poly_order={beta_poly_order}",
        f"# beta1_smooth_passes={beta1_smooth_passes}",
        f"# beta1_smooth_window={beta1_smooth_window}",
        f"# beta1_poly_order={beta1_poly_order}",
        f"# beta2_smooth_passes={beta2_smooth_passes}",
        f"# beta2_smooth_window={beta2_smooth_window}",
        f"# beta2_poly_order={beta2_poly_order}",
        "# beta2_units: preferred *_ps2_per_m columns are beta2_s2_per_m * 1e24; legacy *_ps2_per_km columns contain the same ps2/m numerical values for backward compatibility",
    ]
    with open(beta2_path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(header_lines) + "\n")
        beta2_df.to_csv(f, index=False)


def thickness_folder_path(master_dir, thickness_nm):
    return Path(master_dir) / f"thickness_{int(round(float(thickness_nm)))}nm"


def width_folder_path(master_dir, thickness_nm, width_nm):
    return thickness_folder_path(master_dir, thickness_nm) / f"width_{int(round(float(width_nm)))}nm"


# ============================================================
# GEOMETRY PLOT FOLDER ORGANIZATION OPTIONS
# ============================================================

# When True, each geometry folder is split into quantity-specific subfolders:
#   thickness_XXXnm/width_YYYnm/neff/
#   thickness_XXXnm/width_YYYnm/beta/
#   thickness_XXXnm/width_YYYnm/beta1/
#   thickness_XXXnm/width_YYYnm/beta2/
#   thickness_XXXnm/width_YYYnm/field_profiles/
# This keeps all plots for one geometry together, while still making it easy to
# compare one quantity across modes or inspect one geometry at a time.
SAVE_GEOMETRY_PLOTS_IN_QUANTITY_SUBFOLDERS = True


def quantity_folder_path(master_dir, thickness_nm, width_nm, quantity_name):
    """Return the output folder for one plotted quantity inside one geometry folder."""
    geom_dir = width_folder_path(master_dir, thickness_nm, width_nm)
    if not SAVE_GEOMETRY_PLOTS_IN_QUANTITY_SUBFOLDERS:
        return geom_dir
    safe_quantity = sanitize_output_component(str(quantity_name), max_len=60).lower()
    return geom_dir / safe_quantity


def plots_and_profiles_folder(results_parent):
    """Master folder for beta/dispersion plots and field-profile images."""
    base = f"{run_source_label_for_filename()}_{stack_name_for_filename()}_plots"
    return Path(results_parent) / base


def write_results_gui_relauncher(run_output_dir):
    """Create a self-contained GUI-only relauncher inside one results folder.

    The small launcher loads the existing full-map and optional beta2 CSVs and
    opens the same field/results viewers used after a completed sweep.  A frozen
    copy of this script supplies the GUI classes and embedded material tables,
    but its main() function is never called, so no sweep or launch prompt runs.
    """
    run_output_dir = Path(run_output_dir)
    run_output_dir.mkdir(parents=True, exist_ok=True)
    identity = f"{run_source_label_for_filename()}_{stack_name_for_filename()}"
    engine_name = f"{identity}_gui-engine.py"
    launcher_name = f"{identity}_gui.py"
    engine_path = run_output_dir / engine_name
    launcher_path = run_output_dir / launcher_name

    source_script = Path(__file__).resolve()
    shutil.copy2(source_script, engine_path)

    launcher_text = f'''#!/usr/bin/env python3
"""Reopen the saved interactive results GUI without rerunning the MPB sweep."""
from pathlib import Path
import importlib.util
import sys

HERE = Path(__file__).resolve().parent
ENGINE = HERE / {engine_name!r}

spec = importlib.util.spec_from_file_location("saved_results_gui_engine", ENGINE)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load GUI engine: {{ENGINE}}")
gui = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = gui
spec.loader.exec_module(gui)  # imports definitions only; main() is not called

full_neff = sorted(HERE.glob("*_full-map.csv"))
if not full_neff:
    raise FileNotFoundError(f"No full-map CSV found inside {{HERE}}")
if len(full_neff) > 1:
    print("Multiple full-map CSVs found; opening the newest one.")
results_path = max(full_neff, key=lambda p: p.stat().st_mtime)

beta2_candidates = sorted(HERE.glob("*_beta2.csv"))
beta2_results = None
if beta2_candidates:
    beta2_path = max(beta2_candidates, key=lambda p: p.stat().st_mtime)
    try:
        beta2_results = gui.load_beta2_csv_dataframe(beta2_path)
        print(f"Loaded beta2 data: {{beta2_path.name}}")
    except Exception as exc:
        print(f"Warning: beta2 CSV could not be loaded; opening other results: {{exc}}")

wl_core, n_core, *_ = gui.load_n_model_for_material(
    gui.CORE_MATERIAL_NAME, explicit_file=gui.CORE_N_MODEL_FILE, search_dir=HERE
)
wl_sub, n_sub, *_ = gui.load_n_model_for_material(
    gui.SUBSTRATE_MATERIAL_NAME, explicit_file=gui.SUBSTRATE_N_MODEL_FILE, search_dir=HERE
)
wl_top, n_top, *_ = gui.load_top_cladding_model(HERE)
gui.wl_top_clad = wl_top
gui.n_top_clad = n_top

print(f"Opening saved results: {{results_path.name}}")
print("This is GUI-only mode: the wavelength sweep will not run.")
gui.open_end_of_sweep_gui(
    results_path, wl_core, n_core, wl_sub, n_sub,
    wl_top=wl_top, n_top_table=n_top, beta2_results=beta2_results,
)
'''
    launcher_path.write_text(launcher_text, encoding="utf-8")
    try:
        launcher_path.chmod(0o755)
    except Exception:
        pass
    print(f"Saved GUI-only relauncher to: {launcher_path}")
    return launcher_path, engine_path


def annotate_leaky_filter_on_axis(ax, subset, mode_index=None):
    """Add a compact annotation describing the leaky-point filter used for the plotted data."""
    if subset is None or len(subset) == 0 or "leaky_points_removed" not in subset.columns:
        return
    removed = int(np.nanmax(subset["leaky_points_removed"].to_numpy(dtype=float))) if len(subset) else 0
    before = int(np.nanmax(subset["points_before_leaky_filter"].to_numpy(dtype=float))) if "points_before_leaky_filter" in subset else 0
    if removed > 0 and before > 0:
        msg = f"leaky points hidden: {removed}/{before}"
        if mode_index is not None:
            msg = f"mode {mode_index}: " + msg
        ax.text(
            0.02, 0.98, msg,
            transform=ax.transAxes, va="top", ha="left",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.5", alpha=0.75),
        )


def compact_beta2_treatment_label(filename_suffix="", title_suffix=""):
    """Short plot label for beta2 figures, avoiding long smoothing details in titles."""
    txt = f"{filename_suffix} {title_suffix}".lower()
    if "raw" in txt:
        base = "raw"
    else:
        base = "smoothed"
    if "zoom" in txt:
        base += " zoom"
    return base


def _plot_one_beta2_standard(subset_t, t, ylim, title_suffix, beta2_column, plot_dir, filename_suffix, mode_index=None):
    """Thickness-level beta2 plot. Leaky points have already been removed from beta2_df."""
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        fig.canvas.manager.set_window_title(f"{material_stack_title()} | Beta2 thickness plot")
    except Exception:
        pass
    total_removed = 0
    total_before = 0

    for w in sorted(subset_t["width_nm"].dropna().unique()):
        s = subset_t[np.isclose(subset_t["width_nm"].astype(float), float(w))].sort_values("wavelength_um")
        if "leaky_points_removed" in s.columns and len(s):
            total_removed += int(np.nanmax(s["leaky_points_removed"].to_numpy(dtype=float)))
            total_before += int(np.nanmax(s["points_before_leaky_filter"].to_numpy(dtype=float)))
        ax.plot(
            s["wavelength_um"],
            s[beta2_column],
            linewidth=1.2,
            label=f"{int(round(float(w)))} nm",
        )

    ax.axhline(0, linestyle="--", linewidth=0.8)
    ax.set_xlabel("Wavelength (µm)")
    ax.set_ylabel(MPL_LABEL_BETA2_PS2_PER_KM)
    mode_text = f"mode {int(mode_index)}" if mode_index is not None else "all modes"
    treatment_text = compact_beta2_treatment_label(filename_suffix=filename_suffix, title_suffix=title_suffix)
    ax.set_title(
        f"{material_stack_title()} | β₂ vs wavelength | "
        f"t={int(round(float(t)))} nm | {mode_text} | {treatment_text}"
    )
    ax.set_ylim(*ylim)
    ax.legend(title="Width", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    if total_removed > 0 and total_before > 0:
        ax.text(
            0.02, 0.98,
            f"leaky points hidden before β₂: {total_removed}/{total_before}",
            transform=ax.transAxes,
            va="top", ha="left", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.5", alpha=0.75),
        )

    fig.tight_layout()

    mode_for_name = int(mode_index) if mode_index is not None else 0
    out = plot_dir / f"{typed_output_prefix('beta2')}_mode{mode_for_name}_t{int(round(float(t)))}nm_{filename_suffix}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_beta2_outputs(beta2_df, plot_dir):
    """
    Save the standard thickness-level beta2 plots into each thickness folder.
    In this all-modes version, one independent plot set is written per mode,
    so mode 1 and mode 2 are not mixed on the same width curves.
    """
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    smooth_label = calculation_label_for_plot

    mode_values = [None]
    if "mode_index_for_beta2" in beta2_df.columns:
        mode_values = sorted(int(m) for m in beta2_df["mode_index_for_beta2"].dropna().unique())

    for mode_index in mode_values:
        mode_df = beta2_df
        if mode_index is not None and "mode_index_for_beta2" in beta2_df.columns:
            mode_df = beta2_df[beta2_df["mode_index_for_beta2"].astype(int) == int(mode_index)]

        for t in sorted(mode_df["thickness_nm"].dropna().unique()):
            subset_t = mode_df[np.isclose(mode_df["thickness_nm"].astype(float), float(t))]
            if subset_t.empty:
                continue
            t_dir = thickness_folder_path(plot_dir, t)
            t_dir.mkdir(parents=True, exist_ok=True)

            saved.append(_plot_one_beta2_standard(
                subset_t=subset_t,
                t=t,
                ylim=BETA2_PLOT_YLIMS[0],
                title_suffix=" raw/no-treatment",
                beta2_column="beta2_raw_no_treatment_ps2_per_km",
                plot_dir=t_dir,
                filename_suffix="raw_no_treatment_wide",
                mode_index=mode_index,
            ))

            saved.append(_plot_one_beta2_standard(
                subset_t=subset_t,
                t=t,
                ylim=BETA2_PLOT_YLIMS[1],
                title_suffix=" raw/no-treatment (zoomed)",
                beta2_column="beta2_raw_no_treatment_ps2_per_km",
                plot_dir=t_dir,
                filename_suffix="raw_no_treatment_zoom",
                mode_index=mode_index,
            ))

            saved.append(_plot_one_beta2_standard(
                subset_t=subset_t,
                t=t,
                ylim=BETA2_PLOT_YLIMS[0],
                title_suffix=" smoothed",
                beta2_column="beta2_plot_ps2_per_km",
                plot_dir=t_dir,
                filename_suffix="smoothed_wide",
                mode_index=mode_index,
            ))

            saved.append(_plot_one_beta2_standard(
                subset_t=subset_t,
                t=t,
                ylim=BETA2_PLOT_YLIMS[1],
                title_suffix=" smoothed zoom",
                beta2_column="beta2_plot_ps2_per_km",
                plot_dir=t_dir,
                filename_suffix="smoothed_zoom",
                mode_index=mode_index,
            ))

    return saved


def save_dave2015_figure1_style_dispersion(beta2_df, plot_dir):
    """Save the six-width TE00 beta2 sweep using the Figure 1 axes and colors."""
    if beta2_df is None or beta2_df.empty:
        return []
    d = beta2_df.copy()
    if "mode_index_for_beta2" in d.columns:
        d = d[d["mode_index_for_beta2"].astype(int) == 1]
    d = d[np.isclose(d["thickness_nm"].astype(float), 250.0)]
    if d.empty:
        return []

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    paper_colors = {
        800: "#b7b700",  # olive/yellow
        790: "#d000d0",  # magenta
        770: "#18bfc1",  # cyan
        760: "#ff241c",  # red
        700: "#168b20",  # green
        650: "#1538ff",  # blue
    }
    for width_nm in [800, 790, 770, 760, 700, 650]:
        s = d[np.isclose(d["width_nm"].astype(float), float(width_nm))].sort_values("wavelength_nm")
        if s.empty:
            continue
        ax.plot(
            s["wavelength_nm"], s["beta2_smoothed_ps2_per_m"],
            color=paper_colors[width_nm], linewidth=1.8, label=f"{width_nm} nm",
        )
    ax.axhline(0.0, color="0.55", linestyle=":", linewidth=0.9)
    ax.axvline(1550.0, color="0.55", linestyle=":", linewidth=0.9)
    ax.set_xlim(1350, 1875)
    ax.set_ylim(-1.0, 0.9)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(r"$\beta_2$ (ps$^2$/m)")
    ax.set_title("Dave et al. 2015 Figure 1 reproduction | TE$_{00}$ | 250 nm height")
    ax.grid(False)
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    fig.tight_layout()
    png = plot_dir / f"{typed_output_prefix('Dave2015-Fig1-beta2-TE00')}.png"
    pdf = plot_dir / f"{typed_output_prefix('Dave2015-Fig1-beta2-TE00')}.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]

def compute_raw_dispersion_for_plot(g, mode_index):
    """Return raw beta/beta1/beta2 arrays for one geometry/mode after hiding leaky points."""
    beta_col = f"beta_mode_{mode_index}_rad_per_m"
    if beta_col not in g.columns:
        return pd.DataFrame()

    gg0 = g.copy().sort_values("frequency_THz").reset_index(drop=True)
    finite = (
        np.isfinite(gg0["omega_rad_s"].to_numpy(dtype=float))
        & np.isfinite(gg0["wavelength_um"].to_numpy(dtype=float))
        & np.isfinite(gg0[beta_col].to_numpy(dtype=float))
    )
    guided = guided_mask_for_mode(gg0, mode_index)
    if SAVED_DISPERSION_PLOTS_SHOW_LEAKY_POINTS:
        valid = finite
        removed = 0
    else:
        valid = finite & guided
        removed = int(np.sum(finite & ~guided))
    before = int(len(gg0))

    gg = gg0.loc[valid].copy().reset_index(drop=True)
    if len(gg) < 3:
        return pd.DataFrame()

    omega = gg["omega_rad_s"].to_numpy(dtype=float)
    beta = gg[beta_col].to_numpy(dtype=float)
    beta1 = np.gradient(beta, omega)
    beta2 = np.gradient(beta1, omega)

    return pd.DataFrame({
        "wavelength_um": gg["wavelength_um"].to_numpy(dtype=float),
        "frequency_THz": gg["frequency_THz"].to_numpy(dtype=float),
        "mode_index": int(mode_index),
        "neff": gg[f"neff_mode_{mode_index}"].to_numpy(dtype=float) if f"neff_mode_{mode_index}" in gg else np.nan,
        "beta_rad_per_m": beta,
        "beta1_s_per_m": beta1,
        "beta2_ps2_per_km": beta2 * 1e24,
        "leaky_points_removed": removed,
        "points_before_leaky_filter": before,
    })


def save_geometry_mode_plots(raw_df, master_plot_dir):
    """
    For each thickness/width geometry folder, save quantity-specific plot sets.

    Default folder layout:
        <plots_root>/thickness_XXXnm/width_YYYnm/neff/
        <plots_root>/thickness_XXXnm/width_YYYnm/beta/
        <plots_root>/thickness_XXXnm/width_YYYnm/beta1/
        <plots_root>/thickness_XXXnm/width_YYYnm/beta2/
        <plots_root>/thickness_XXXnm/width_YYYnm/summary_comparison/

    Each quantity plot contains all simulated modes for that geometry.  The
    summary_comparison plot overlays normalized neff, beta, beta1, and beta2
    trends so the relationship between quantities can be inspected quickly.
    """
    saved = []
    master_plot_dir = Path(master_plot_dir)

    for (t, w), g in raw_df.groupby(["thickness_nm", "width_nm"], sort=True):
        geom_dir = width_folder_path(master_plot_dir, t, w)
        geom_dir.mkdir(parents=True, exist_ok=True)

        per_mode = []
        for mode_index in range(1, NUM_MODES + 1):
            d = compute_raw_dispersion_for_plot(g, mode_index)
            if not d.empty:
                per_mode.append(d)

        if not per_mode:
            continue

        plot_df = pd.concat(per_mode, ignore_index=True)

        plot_specs = [
            {
                "quantity_folder": "neff",
                "column": "neff",
                "ylabel": "Effective index $n_{eff}$",
                "title_qty": "Effective index $n_{eff}$",
                "suffix": "neff_all_modes",
            },
            {
                "quantity_folder": "beta",
                "column": "beta_rad_per_m",
                "ylabel": MPL_LABEL_BETA,
                "title_qty": MPL_TITLE_RAW_BETA,
                "suffix": "raw_beta_all_modes",
            },
            {
                "quantity_folder": "beta1",
                "column": "beta1_s_per_m",
                "ylabel": MPL_LABEL_BETA1,
                "title_qty": MPL_TITLE_RAW_BETA1,
                "suffix": "raw_beta1_all_modes",
            },
            {
                "quantity_folder": "beta2",
                "column": "beta2_ps2_per_km",
                "ylabel": MPL_LABEL_BETA2_PS2_PER_KM,
                "title_qty": MPL_TITLE_RAW_BETA2,
                "suffix": "raw_beta2_all_modes",
            },
        ]

        for spec in plot_specs:
            col = spec["column"]
            ylabel = spec["ylabel"]
            title_qty = spec["title_qty"]
            suffix = spec["suffix"]
            quantity_dir = quantity_folder_path(master_plot_dir, t, w, spec["quantity_folder"])
            quantity_dir.mkdir(parents=True, exist_ok=True)

            fig, ax = plt.subplots(figsize=(8, 5))
            try:
                fig.canvas.manager.set_window_title(
                    f"{material_stack_title()} | {spec['quantity_folder']} plot: "
                    f"t={int(round(float(t)))}nm w={int(round(float(w)))}nm"
                )
            except Exception:
                pass
            removed_total = 0
            before_total = 0

            for mode_index in range(1, NUM_MODES + 1):
                s = plot_df[plot_df["mode_index"] == mode_index].sort_values("wavelength_um")
                if s.empty or col not in s.columns:
                    continue
                removed_total += int(np.nanmax(s["leaky_points_removed"].to_numpy(dtype=float)))
                before_total += int(np.nanmax(s["points_before_leaky_filter"].to_numpy(dtype=float)))
                ax.plot(s["wavelength_um"], s[col], linewidth=1.2, label=f"mode {mode_index}")

            ax.set_xlabel("Wavelength (µm)")
            ax.set_ylabel(ylabel)
            ax.set_title(
                f"{material_stack_title()} | {title_qty} — "
                f"t={int(round(float(t)))} nm, w={int(round(float(w)))} nm"
            )
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

            if removed_total > 0 and before_total > 0:
                ax.text(
                    0.02, 0.98,
                    f"leaky points hidden: {removed_total}/{before_total}",
                    transform=ax.transAxes, va="top", ha="left", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.5", alpha=0.75),
                )

            fig.tight_layout()
            out = quantity_dir / (
                f"t{int(round(float(t)))}nm_"
                f"w{int(round(float(w)))}nm_{suffix}.png"
            )
            fig.savefig(out, dpi=200)
            plt.close(fig)
            saved.append(out)

        # Extra geometry-local comparison plot.  Values are normalized per mode
        # and quantity so different physical units can be inspected together.
        comparison_dir = quantity_folder_path(master_plot_dir, t, w, "summary_comparison")
        comparison_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 5.5))
        try:
            fig.canvas.manager.set_window_title(
                f"{material_stack_title()} | normalized quantity comparison: "
                f"t={int(round(float(t)))}nm w={int(round(float(w)))}nm"
            )
        except Exception:
            pass

        comparison_columns = [
            ("neff", "n_eff"),
            ("beta_rad_per_m", "β"),
            ("beta1_s_per_m", "β₁"),
            ("beta2_ps2_per_km", "β₂"),
        ]
        plotted_any = False
        for mode_index in range(1, NUM_MODES + 1):
            s = plot_df[plot_df["mode_index"] == mode_index].sort_values("wavelength_um")
            if s.empty:
                continue
            for col, label in comparison_columns:
                if col not in s.columns:
                    continue
                x = s["wavelength_um"].to_numpy(dtype=float)
                y = s[col].to_numpy(dtype=float)
                mask = np.isfinite(x) & np.isfinite(y)
                if np.sum(mask) < 2:
                    continue
                yy = y[mask]
                span = float(np.nanmax(yy) - np.nanmin(yy))
                if span <= 0 or not np.isfinite(span):
                    y_norm = np.zeros_like(yy)
                else:
                    y_norm = (yy - float(np.nanmean(yy))) / span
                ax.plot(x[mask], y_norm, linewidth=1.0, label=f"mode {mode_index} {label}")
                plotted_any = True

        if plotted_any:
            ax.axhline(0, linestyle="--", linewidth=0.8)
            ax.set_xlabel("Wavelength (µm)")
            ax.set_ylabel("Normalized trend, centered per curve")
            ax.set_title(
                f"{material_stack_title()} | normalized quantity comparison — "
                f"t={int(round(float(t)))} nm, w={int(round(float(w)))} nm"
            )
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, ncol=2)
            fig.tight_layout()
            out = comparison_dir / (
                f"t{int(round(float(t)))}nm_"
                f"w{int(round(float(w)))}nm_normalized_quantity_comparison.png"
            )
            fig.savefig(out, dpi=200)
            saved.append(out)
        plt.close(fig)

    return saved

def _field_profile_mode_indices():
    """Return user-facing mode indices selected for field-profile export."""
    if isinstance(FIELD_PROFILE_MODES_TO_SAVE, str):
        if FIELD_PROFILE_MODES_TO_SAVE.strip().lower() == "all":
            return list(range(1, int(NUM_MODES) + 1))
        raise ValueError(
            "FIELD_PROFILE_MODES_TO_SAVE must be 'all' or a list of mode numbers, "
            f"got {FIELD_PROFILE_MODES_TO_SAVE!r}"
        )

    modes = [int(m) for m in FIELD_PROFILE_MODES_TO_SAVE]
    modes = [m for m in modes if 1 <= m <= int(NUM_MODES)]
    if not modes:
        raise ValueError("No valid modes selected in FIELD_PROFILE_MODES_TO_SAVE")
    return sorted(set(modes))


def _nearest_indices(values, targets):
    values = np.asarray(values, dtype=float)
    out = []
    for target in targets:
        if len(values) == 0 or not np.isfinite(float(target)):
            continue
        out.append(int(np.argmin(np.abs(values - float(target)))))
    return out


def _unique_indices_preserve_order(indices, n):
    seen = set()
    out = []
    for idx in indices:
        idx = int(idx)
        if idx < 0 or idx >= int(n) or idx in seen:
            continue
        seen.add(idx)
        out.append(idx)
    return out


def select_field_profile_rows_for_geometry(g):
    """Choose rows/wavelengths where field profiles should be exported."""
    gg = g.copy().sort_values("wavelength_um").reset_index(drop=True)
    if gg.empty:
        return []

    mode = str(FIELD_PROFILE_SELECTION_MODE).strip().lower()
    n = len(gg)

    if mode == "first_middle_last":
        labels = ["first", "middle", "last"]
        indices = [0, n // 2, n - 1]

    elif mode == "middle":
        labels = ["middle"]
        indices = [n // 2]

    elif mode == "uniform_wavelength":
        count = max(1, int(FIELD_PROFILE_N_POINTS))
        targets = np.linspace(float(gg["wavelength_um"].min()), float(gg["wavelength_um"].max()), count)
        indices = _nearest_indices(gg["wavelength_um"].to_numpy(dtype=float), targets)
        labels = [f"wvl_sample{i+1:02d}" for i in range(len(indices))]

    elif mode == "uniform_frequency":
        count = max(1, int(FIELD_PROFILE_N_POINTS))
        # The dataframe is wavelength-sorted, so select by nearest frequency but keep the selected rows.
        targets = np.linspace(float(gg["frequency_THz"].min()), float(gg["frequency_THz"].max()), count)
        indices = _nearest_indices(gg["frequency_THz"].to_numpy(dtype=float), targets)
        labels = [f"frq_sample{i+1:02d}" for i in range(len(indices))]

    elif mode == "specific_wavelengths_um":
        indices = _nearest_indices(gg["wavelength_um"].to_numpy(dtype=float), FIELD_PROFILE_WAVELENGTHS_UM)
        labels = [f"wvl_target{i+1:02d}" for i in range(len(indices))]

    elif mode == "specific_frequencies_thz":
        indices = _nearest_indices(gg["frequency_THz"].to_numpy(dtype=float), FIELD_PROFILE_FREQUENCIES_THz)
        labels = [f"frq_target{i+1:02d}" for i in range(len(indices))]

    else:
        raise ValueError(
            "Unknown FIELD_PROFILE_SELECTION_MODE. Use one of: "
            "first_middle_last, middle, uniform_wavelength, uniform_frequency, "
            "specific_wavelengths_um, specific_frequencies_THz"
        )

    unique_indices = _unique_indices_preserve_order(indices, n)

    # If duplicate targets collapsed to fewer rows, regenerate labels with the final count.
    if len(unique_indices) != len(labels):
        labels = [f"selected{i+1:02d}" for i in range(len(unique_indices))]

    return [(label, int(idx), gg.loc[int(idx)]) for label, idx in zip(labels, unique_indices)]


def save_field_profiles_selected_points(raw_df, wl_core, n_core_table, wl_sio2, n_sio2, master_plot_dir):
    """
    Save selected electric-field profiles for every geometry.

    The selected wavelength/frequency points are controlled by the
    ELECTRIC-FIELD PROFILE EXPORT OPTIONS block near the top of the script.
    """
    saved = []
    master_plot_dir = Path(master_plot_dir)

    if not SAVE_FIELD_PROFILES:
        return saved

    selected_modes = _field_profile_mode_indices()

    for (t, w), g in raw_df.groupby(["thickness_nm", "width_nm"], sort=True):
        selected_rows = select_field_profile_rows_for_geometry(g)
        if not selected_rows:
            continue

        for label, _idx, row in selected_rows:
            wavelength_um = float(row["wavelength_um"])
            frequency_THz = float(row["frequency_THz"])
            try:
                n_core = interp_checked(wl_core, n_core_table, wavelength_um, CORE_MATERIAL_NAME)
                n_sub = interp_checked(wl_sio2, n_sio2, wavelength_um, SUBSTRATE_MATERIAL_NAME)
                n_top = top_cladding_index_at_wavelength(wavelength_um)

                set_active_cell_and_resolution_for_geometry(w, t)

                for mode_index in selected_modes:
                    solved = solve_mode_with_field(
                        wavelength_um=wavelength_um,
                        n_core=n_core,
                        n_sub=n_sub,
                        n_top=n_top,
                        width_um=float(w) / 1000.0,
                        thickness_um=float(t) / 1000.0,
                        mode_index=int(mode_index),
                    )
                    geom_dir = width_folder_path(master_plot_dir, t, w) / FIELD_PROFILE_FOLDER_NAME
                    geom_dir.mkdir(parents=True, exist_ok=True)
                    out = geom_dir / (
                        f"field_{label}_"
                        f"t{int(round(float(t)))}nm_w{int(round(float(w)))}nm_"
                        f"wl{format_name_number(1000.0*wavelength_um, 1)}nm_"
                        f"frq{format_name_number(frequency_THz, 3)}THz_"
                        f"mode{int(mode_index)}.png"
                    )
                    saved.append(save_static_field_profile_image(
                        solved, float(w), float(t), wavelength_um, int(mode_index), n_core, n_sub, out
                    ))
            except Exception as exc:
                print(
                    f"Could not save {label} field profile for t={t:g} nm, w={w:g} nm, "
                    f"λ={1000.0*wavelength_um:g} nm, f={frequency_THz:g} THz: {exc}"
                )

    return saved


# Backward-compatible wrapper for older calls.
def save_field_profiles_start_mid_end(raw_df, wl_core, n_core_table, wl_sio2, n_sio2, master_plot_dir):
    return save_field_profiles_selected_points(
        raw_df, wl_core, n_core_table, wl_sio2, n_sio2, master_plot_dir
    )


def run_beta2_postprocessing_from_results(results_path):
    """Run beta2 extraction, plotting, octave-span analysis, and structured plot export.

    This all-modes version processes every requested mode independently.
    With DISPERSION_BETA2_MODE_INDEX = "all", it processes mode 1..NUM_MODES
    and writes a single beta2 CSV containing all modes, distinguished by
    mode_index_for_beta2.
    """
    results_path = Path(results_path)
    print("\nStarting integrated beta2 + octave-span post-processing for all requested modes...")

    raw_df = pd.read_csv(results_path, comment="#")
    required = ["width_nm", "thickness_nm", "frequency_THz", "wavelength_um", "omega_rad_s"]
    missing = [c for c in required if c not in raw_df.columns]
    if missing:
        raise ValueError(f"Cannot run beta2 post-processing; missing columns: {missing}")

    modes_to_process = beta2_mode_indices_to_process(raw_df)
    if not modes_to_process:
        raise ValueError("Cannot run beta2 post-processing; no requested beta_mode_N_rad_per_m columns are present.")

    processed_groups = []
    skipped_groups = []
    for mode_index in modes_to_process:
        beta_col = f"beta_mode_{mode_index}_rad_per_m"
        if beta_col not in raw_df.columns:
            skipped_groups.append(("all_geometries", int(mode_index), "missing_beta_column"))
            continue

        for (thi, wid), g in raw_df.groupby(["thickness_nm", "width_nm"], sort=True):
            out = compute_beta2_for_group_from_sweep(g, mode_index=int(mode_index))
            if not out.empty:
                processed_groups.append(out)
            else:
                skipped_groups.append((thi, wid, int(mode_index)))

    if not processed_groups:
        raise ValueError("No valid geometry/mode groups found with enough finite non-leaky points for beta2 calculation.")

    beta2_df = pd.concat(processed_groups, ignore_index=True)
    beta2_df = beta2_df.sort_values(["thickness_nm", "width_nm", "mode_index_for_beta2", "wavelength_nm"]).reset_index(drop=True)
    oct_df = make_beta2_octave_summary(beta2_df)

    beta2_path = results_path.parent / build_beta2_output_filename()
    oct_path = results_path.parent / build_oct_span_output_filename()

    plot_dir = plots_and_profiles_folder(results_path.parent)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Save each product independently.  A failure in an optional octave-span
    # summary must never prevent the ordinary geometry plots from being made.
    write_beta2_csv_with_report(beta2_path, beta2_df, results_path.name)
    oct_path_saved = None
    try:
        with open(oct_path, "w", encoding="utf-8", newline="") as f:
            f.write(f"# Generated by integrated octave-span post-processing inside MPB sweep script\n")
            f.write(f"# source_beta2_csv={beta2_path.name}\n")
            f.write(f"# beta2_modes_processed={modes_to_process}\n")
            f.write(f"# octave criterion: frq_zdw_higher_thz / frq_zdw_lower_thz >= 2\n")
            f.write(f"# open-window fix: if beta2 has one real ZDW and stays anomalous to a sweep edge, the known ZDW is still reported while octave_ratio remains NaN\n")
            f.write(f"# leaky-mode filter: points flagged by is_guided_by_neff_mode_N=False are hidden per mode before beta2 processing and plotting\n")
            oct_df.to_csv(f, index=False)
        oct_path_saved = oct_path
    except Exception as exc:
        print(f"Warning: octave-span CSV could not be saved; continuing with plots: {exc}")

    plot_paths = []
    if MAKE_BETA2_PLOTS:
        plot_jobs = [
            ("beta2 plots", lambda: plot_beta2_outputs(beta2_df, plot_dir)),
            ("geometry mode plots", lambda: save_geometry_mode_plots(raw_df, plot_dir)),
            ("Dave2015 comparison plot", lambda: save_dave2015_figure1_style_dispersion(beta2_df, plot_dir)),
        ]
        for job_name, job in plot_jobs:
            try:
                made = job()
                if made is None:
                    continue
                if isinstance(made, (list, tuple)):
                    plot_paths.extend(made)
                else:
                    plot_paths.append(made)
            except Exception as exc:
                print(f"Warning: could not save {job_name}; continuing: {exc}")

    print("Integrated beta2 post-processing complete.")
    print(f"Modes processed          : {modes_to_process}")
    print(f"Beta2 CSV saved to       : {beta2_path}")
    if oct_path_saved is not None:
        print(f"Octave-span CSV saved to : {oct_path_saved}")
    else:
        print("Octave-span CSV          : not saved (see warning above)")
    if MAKE_BETA2_PLOTS:
        print(f"Structured plots saved in: {plot_dir}")
        print(f"Number of plot images    : {len(plot_paths)}")
    if skipped_groups:
        print(f"Warning: {len(skipped_groups)} geometry/mode group(s) had too few finite non-leaky points for beta2.")
    print(f"Processed geometry/mode summaries: {oct_df.shape[0] if not oct_df.empty else 0}")
    if not oct_df.empty and "is_octave_spanning" in oct_df:
        print(f"Octave-spanning geometry/mode cases: {int(oct_df['is_octave_spanning'].sum())}")

    return beta2_path, oct_path_saved, plot_paths, oct_df

def save_static_field_profile_image(solved, width_nm, thickness_nm, wavelength_um, mode_index, n_core, n_sub, out_path):
    """
    Save one field-viewer-like PNG for a solved mode profile.

    This version saves the full Matplotlib exposition screen: field panel,
    colorbar, and right-side metadata panel, instead of saving only the
    cropped mode-profile axes.
    """
    width_um = float(width_nm) / 1000.0
    thickness_um = float(thickness_nm) / 1000.0
    set_active_cell_and_resolution_for_geometry(width_nm, thickness_nm)

    eps = solved["epsilon"]
    intensity = solved["intensity"]
    vx = solved["vx"]
    vy = solved["vy"]

    x = np.linspace(-SX_UM / 2, SX_UM / 2, intensity.shape[1])
    y = np.linspace(-SY_UM / 2, SY_UM / 2, intensity.shape[0])
    xx, yy = np.meshgrid(x, y)

    fig = plt.figure(figsize=(15, 9.5))
    try:
        fig.canvas.manager.set_window_title(f"{material_stack_title()} | Saved electric-field profile")
    except Exception:
        pass
    fig.suptitle(
        electric_field_profile_title(),
        fontsize=13,
        weight="bold",
        y=0.985,
    )
    ax = fig.add_axes([0.05, 0.12, 0.52, 0.78])
    ax_info = fig.add_axes([0.61, 0.12, 0.35, 0.78])
    ax_info.axis("off")

    im = ax.imshow(
        intensity,
        origin="lower",
        extent=[x.min(), x.max(), y.min(), y.max()],
        aspect="equal",
        cmap=make_comsol_like_cmap(),
        interpolation="bilinear",
    )

    eps_boundary = np.where(eps > 1.05, 1.0, 0.0)
    ax.contour(x, y, eps_boundary, levels=[0.5], linewidths=1.2)
    ax.quiver(
        xx[::QUIVER_STRIDE, ::QUIVER_STRIDE],
        yy[::QUIVER_STRIDE, ::QUIVER_STRIDE],
        vx[::QUIVER_STRIDE, ::QUIVER_STRIDE],
        vy[::QUIVER_STRIDE, ::QUIVER_STRIDE],
        pivot="mid",
        angles="xy",
        scale_units="xy",
        scale=QUIVER_SCALE,
        width=QUIVER_WIDTH,
    )

    core_bottom_y, core_top_y = core_y_bounds_um(thickness_um)
    substrate_height, substrate_center_y = substrate_block_geometry_um(thickness_um)
    ax.add_patch(plt.Rectangle((-width_um / 2, core_bottom_y), width_um, thickness_um, fill=False, linewidth=1.5))
    if substrate_height > 0:
        ax.add_patch(plt.Rectangle((-SX_UM / 2, -SY_UM / 2), SX_UM, substrate_height, fill=False, linewidth=1.0, linestyle="--"))

    mode_order_label = solved.get("mode_order_guess", "Unknown")
    guidance_label = solved.get("guidance_class", "unknown")
    pol_label = guess_mode_type_from_ex_ey_ratio(
        solved.get("frac_ex_core", np.nan),
        solved.get("frac_ey_core", np.nan),
        threshold=MODE_TYPE_RATIO_THRESHOLD,
    )

    ax.set_title(
        f"{material_stack_title()} | Mode {mode_index} field-profile export\n"
        f"t={float(thickness_nm):.0f} nm, w={float(width_nm):.0f} nm, "
        f"λ={1000.0 * float(wavelength_um):.1f} nm — {guidance_label}, {mode_order_label}",
        fontsize=13,
        weight="bold",
    )
    ax.set_xlabel("x [µm]")
    ax.set_ylabel("y [µm]")
    ax.set_xlim(-SX_UM / 2, SX_UM / 2)
    ax.set_ylim(-SY_UM / 2, SY_UM / 2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Normalized |E|")

    summary = (
        f"Saved field-profile screen\n"
        f"--------------------------\n"
        f"input file = {get_input_simulation_file_name()}\n"
        f"width      = {float(width_nm):.0f} nm\n"
        f"thickness  = {float(thickness_nm):.0f} nm\n"
        f"wavelength = {1000.0 * float(wavelength_um):.1f} nm\n"
        f"mode       = {int(mode_index)} (neff-sorted)\n"
        f"raw band   = {solved.get('raw_mpb_band', 'n/a')}\n"
        f"\n"
        f"Materials\n"
        f"---------\n"
        f"core       = {CORE_MATERIAL_NAME}\n"
        f"substrate  = {SUBSTRATE_MATERIAL_NAME}\n"
        f"top clad   = {TOP_CLADDING_MATERIAL_NAME}\n"
        f"n_core     = {n_core:.6f}\n"
        f"n_sub      = {n_sub:.6f}\n"
        f"n_eff      = {solved.get('neff', np.nan):.6f}\n"
        f"Aeff       = {solved.get('Aeff_um2', np.nan):.6f} um^2\n"
        f"\n"
        f"Mode classification\n"
        f"-------------------\n"
        f"guidance   = {guidance_label}\n"
        f"pol class  = {pol_label}\n"
        f"lobe class = {mode_order_label}\n"
        f"lobes      = {solved.get('lobe_count_total', np.nan)} total "
        f"(x={solved.get('lobe_count_x', np.nan)}, y={solved.get('lobe_count_y', np.nan)})\n"
        f"orientation= {solved.get('lobe_orientation', 'Unknown')}\n"
        f"component  = {solved.get('dominant_component_for_lobes', 'Unknown')}\n"
        f"\n"
        f"Core polarization\n"
        f"-----------------\n"
        f"angle      = {solved.get('angle_deg_core', np.nan):.2f} deg\n"
        f"frac Ex    = {solved.get('frac_ex_core', np.nan):.3f}\n"
        f"frac Ey    = {solved.get('frac_ey_core', np.nan):.3f}\n"
        f"frac Ez    = {solved.get('frac_ez_core', np.nan):.3f}\n"
        f"Ex/Ey      = {solved.get('frac_ex_over_ey_core', np.nan):.3f}\n"
    )
    ax_info.text(
        0.0, 1.0, summary, transform=ax_info.transAxes,
        va="top", ha="left", fontsize=9.5, family="monospace", linespacing=1.05,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_field_profiles_at_min_beta2(oct_df, wl_core, n_core_table, wl_sio2, n_sio2, output_dir):
    """Save mode-profile images at the beta2-minimum wavelength for each geometry."""
    if oct_df is None or oct_df.empty:
        return []

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    for _, row in oct_df.iterrows():
        width_nm = float(row["width_nm"])
        thickness_nm = float(row["thickness_nm"])
        wavelength_nm = float(row["wvl_min_beta2_nm"])
        if not np.isfinite(wavelength_nm):
            continue
        wavelength_um = wavelength_nm / 1000.0

        try:
            n_core = interp_checked(wl_core, n_core_table, wavelength_um, CORE_MATERIAL_NAME)
            n_sub = interp_checked(wl_sio2, n_sio2, wavelength_um, SUBSTRATE_MATERIAL_NAME)
            n_top = top_cladding_index_at_wavelength(wavelength_um)
            for mode_index in FIELD_PROFILE_MODES_TO_SAVE:
                solved = solve_mode_with_field(
                    wavelength_um=wavelength_um,
                    n_core=n_core,
                    n_sub=n_sub,
                    n_top=n_top,
                    width_um=width_nm / 1000.0,
                    thickness_um=thickness_nm / 1000.0,
                    mode_index=int(mode_index),
                )
                wl_label = format_name_number(wavelength_nm, 1)
                name = (
                    f"field_t{int(round(thickness_nm))}nm_"
                    f"w{int(round(width_nm))}nm_"
                    f"minB2wl{wl_label}nm_"
                    f"mode{int(mode_index)}.png"
                )
                out = output_dir / name
                saved.append(save_static_field_profile_image(
                    solved, width_nm, thickness_nm, wavelength_um, int(mode_index), n_core, n_sub, out
                ))
        except Exception as exc:
            print(
                f"Could not save field profile for t={thickness_nm:g} nm, "
                f"w={width_nm:g} nm, λ={wavelength_nm:g} nm: {exc}"
            )

    return saved


def make_comsol_like_cmap():
    colors = [
        (0.0, "#00124b"),
        (0.12, "#003caa"),
        (0.26, "#00a3ff"),
        (0.42, "#00d7c3"),
        (0.58, "#7ee000"),
        (0.75, "#ffd400"),
        (0.88, "#ff7a00"),
        (1.0, "#b30000"),
    ]
    return LinearSegmentedColormap.from_list("comsol_like", colors)


def find_unique_sorted(data, colname):
    vals = np.array(data[colname], dtype=float)
    vals = vals[np.isfinite(vals)]
    vals = np.unique(np.round(vals, 12))
    vals.sort()
    return vals


class SweepFieldViewer:
    def __init__(self, results, wl_core, n_core_table, wl_sio2, n_sio2, wl_top=None, n_top_table=None, material_contexts=None):
        if material_contexts is None:
            material_contexts = [{
                "label": f"{CORE_MATERIAL_NAME}-{SUBSTRATE_MATERIAL_NAME}-{TOP_CLADDING_MATERIAL_NAME}",
                "results": results,
                "core": CORE_MATERIAL_NAME,
                "substrate": SUBSTRATE_MATERIAL_NAME,
                "top": TOP_CLADDING_MATERIAL_NAME,
                "wl_core": wl_core,
                "n_core_table": n_core_table,
                "wl_sub": wl_sio2,
                "n_sub_table": n_sio2,
                "wl_top": wl_top if wl_top is not None else wl_sio2,
                "n_top_table": n_top_table if n_top_table is not None else n_sio2,
            }]
        self.material_contexts = material_contexts
        self.isys = 0
        self.all_material_systems = False
        self._load_current_material_context(reset_indices=True)

        self.cmap = make_comsol_like_cmap()
        # Same robust TextBox pattern used by the dispersion/numerical-results window.
        # This avoids TkAgg/WSL focus problems when both GUI windows are open.
        self._in_update_plot = False
        self._build_figure()
        self.update_plot(None)

    def _load_current_material_context(self, reset_indices=False):
        ctx = self.material_contexts[self.isys]
        self.current_material_context = ctx
        self.results = ctx["results"]
        self.wl_core = ctx["wl_core"]
        self.n_core_table = ctx["n_core_table"]
        self.wl_sio2 = ctx["wl_sub"]
        self.n_sio2 = ctx["n_sub_table"]
        self.wl_top_clad = ctx["wl_top"]
        self.n_top_clad = ctx["n_top_table"]
        self.core_name = ctx["core"]
        self.substrate_name = ctx["substrate"]
        self.top_name = ctx["top"]
        self.material_labels = [c["label"] for c in self.material_contexts]
        self.label = ctx.get("label", f"system {self.isys + 1}")

        self.widths = find_unique_sorted(self.results, "width_nm")
        self.thicknesses = find_unique_sorted(self.results, "thickness_nm")
        self.wavelengths = find_unique_sorted(self.results, "wavelength_um")
        self.modes = np.arange(1, NUM_MODES + 1, dtype=int)

        if reset_indices or not hasattr(self, "iw"):
            self.iw = 0
            self.it = 0
            self.il = 0
            self.im = 0
        else:
            self.iw = min(self.iw, max(len(self.widths) - 1, 0))
            self.it = min(self.it, max(len(self.thicknesses) - 1, 0))
            self.il = min(self.il, max(len(self.wavelengths) - 1, 0))
            self.im = min(self.im, max(len(self.modes) - 1, 0))

    def on_prev_material_system(self, _event):
        new_index = self._step_index(self.isys, -1, len(self.material_contexts))
        self._switch_material_context_preserving_selectors(new_index)
        self.update_plot(None)

    def on_next_material_system(self, _event):
        new_index = self._step_index(self.isys, 1, len(self.material_contexts))
        self._switch_material_context_preserving_selectors(new_index)
        self.update_plot(None)

    def on_submit_material_system(self, text):
        self._apply_material_system_text_no_draw(text)
        self.update_plot(None)

    def _extract_geometry_pairs_from_dataframes(self):
        """Return actual available (thickness_nm, width_nm) pairs from loaded data.

        The dispersion viewer must not assume that every width exists for every
        thickness.  In explicit-pairs sweeps, the valid geometry set is the list
        of simulated pairs only.  Using this list fixes cases where a width such
        as 500 nm is present in the run but disappears from the viewer because
        the code accidentally filters it with the wrong thickness.
        """
        pairs = set()
        for df in [getattr(self, "results", pd.DataFrame()), getattr(self, "beta2_results", pd.DataFrame())]:
            df = sweep_data_to_dataframe(df)
            if df is None or df.empty or "width_nm" not in df.columns or "thickness_nm" not in df.columns:
                continue
            wvals = pd.to_numeric(df["width_nm"], errors="coerce")
            tvals = pd.to_numeric(df["thickness_nm"], errors="coerce")
            valid = np.isfinite(wvals) & np.isfinite(tvals)
            for t, w in zip(tvals[valid], wvals[valid]):
                pairs.add((float(t), float(w)))
        return sorted(pairs, key=lambda tw: (tw[0], tw[1]))

    def _selected_geometry_pairs_for_plot(self):
        """Return actual geometry pairs selected by Width/Thickness/All controls.

        Rules:
        - Width=All, Thickness=All -> all simulated geometry pairs.
        - Width=All, fixed thickness -> all simulated widths at that thickness.
        - Fixed width, Thickness=All -> all simulated thicknesses at that width.
        - Fixed/fixed -> the pair only if it was actually simulated.

        This prevents the old Cartesian-product bug in pair sweeps.
        """
        pairs = list(getattr(self, "geometry_pairs_tw", []))
        if not pairs:
            selected_widths = list(map(float, self.widths)) if self.all_widths else ([float(self.widths[self.iw])] if len(self.widths) else [np.nan])
            selected_thicknesses = list(map(float, self.thicknesses)) if self.all_thicknesses else ([float(self.thicknesses[self.it])] if len(self.thicknesses) else [np.nan])
            return [(float(t), float(w)) for t in selected_thicknesses for w in selected_widths]

        if not self.all_thicknesses and len(self.thicknesses):
            t0 = float(self.thicknesses[self.it])
            pairs = [(t, w) for (t, w) in pairs if np.isclose(t, t0)]
        if not self.all_widths and len(self.widths):
            w0 = float(self.widths[self.iw])
            pairs = [(t, w) for (t, w) in pairs if np.isclose(w, w0)]
        return pairs

    def _geometry_availability_text(self, max_items=18):
        pairs = list(getattr(self, "geometry_pairs_tw", []))
        if not pairs:
            return "geometry pairs = unavailable"
        items = [f"t{t:.0f}/w{w:.0f}" for t, w in pairs[:max_items]]
        suffix = "" if len(pairs) <= max_items else f" ... +{len(pairs)-max_items} more"
        return "geometry pairs = " + ", ".join(items) + suffix

    def _build_figure(self):
        # Adaptive-layout GUI: axes are still Matplotlib axes, but their
        # normalized positions and font sizes are recomputed on resize.
        # This keeps the plot, info panel, and controls in the same relative
        # order when the user changes the window size.
        self._control_rows = []
        self.fig = plt.figure(figsize=(16.5, 9.5))
        self.fig.suptitle(
            self._field_window_title(),
            fontsize=13,
            weight="bold",
            y=0.985,
        )
        self.ax_field = self.fig.add_axes([0.05, 0.12, 0.50, 0.78])
        self.ax_info = self.fig.add_axes([0.60, 0.50, 0.37, 0.43])
        self.ax_info.axis("off")

        # Controls live below the text panel, with the control axes fixed.
        # Keeping all control axes fixed and never clearing them is important for TextBox focus.
        control_y = [0.410, 0.326, 0.242, 0.158, 0.074]
        self._make_step_controls(
            label="Material",
            y=control_y[0],
            prev_callback=self.on_prev_material_system,
            next_callback=self.on_next_material_system,
            value_attr="material_system_value_text",
            submit_callback=self.on_submit_material_system,
        )
        self._make_step_controls(
            label="Width",
            y=control_y[1],
            prev_callback=self.on_prev_width,
            next_callback=self.on_next_width,
            value_attr="width_value_text",
            submit_callback=self.on_submit_width,
        )
        self._make_step_controls(
            label="Thickness",
            y=control_y[2],
            prev_callback=self.on_prev_thickness,
            next_callback=self.on_next_thickness,
            value_attr="thickness_value_text",
            submit_callback=self.on_submit_thickness,
        )
        self._make_step_controls(
            label="Wavelength",
            y=control_y[3],
            prev_callback=self.on_prev_wavelength,
            next_callback=self.on_next_wavelength,
            value_attr="wavelength_value_text",
            submit_callback=self.on_submit_wavelength,
        )
        self._make_step_controls(
            label="Mode",
            y=control_y[4],
            prev_callback=self.on_prev_mode,
            next_callback=self.on_next_mode,
            value_attr="mode_value_text",
            submit_callback=self.on_submit_mode,
        )

        # Keep references alive; this helps TextBox focus/typing on TkAgg/WSL.
        self._all_textboxes = [
            self.material_system_value_text,
            self.width_value_text,
            self.thickness_value_text,
            self.wavelength_value_text,
            self.mode_value_text,
        ]


        self.status_text = self.ax_info.text(
            0.0, 1.0, "", va="top", ha="left", fontsize=7.6, family="monospace",
            linespacing=0.88, transform=self.ax_info.transAxes,
            clip_on=True
        )
        self.cbar = None
        self.im_artist = None
        try:
            self.fig.canvas.mpl_connect("resize_event", self._on_resize_keep_controls_readable)
        except Exception:
            pass
        self._apply_responsive_layout()

    def _responsive_scale(self):
        try:
            w, h = self.fig.get_size_inches()
            return max(0.62, min(1.15, min(w / 16.5, h / 9.5)))
        except Exception:
            return 1.0

    def _set_button_font(self, btn, size):
        try:
            btn.label.set_fontsize(size)
        except Exception:
            pass

    def _set_textbox_font(self, tb, size):
        try:
            tb.text_disp.set_fontsize(size)
        except Exception:
            pass
        try:
            tb.label.set_fontsize(size)
        except Exception:
            pass

    def _apply_responsive_layout(self):
        """Reposition and rescale the field-profile GUI after a window resize."""
        try:
            w, h = self.fig.get_size_inches()
            scale = self._responsive_scale()
            right_x = 0.600
            right_w = 0.375
            plot_w = 0.500 if w >= 13 else 0.475
            self.ax_field.set_position([0.055, 0.120, plot_w, 0.760])
            self.ax_info.set_position([right_x, 0.505, right_w, 0.390])
            # Compress row spacing when the window is short, but preserve order.
            top_y = 0.405
            row_gap = max(0.060, min(0.085, 0.085 * scale))
            row_h = max(0.040, min(0.052, 0.052 * scale))
            for i, row in enumerate(getattr(self, '_control_rows', [])):
                y = top_y - i * row_gap
                row['label_ax'].set_position([right_x, y + 0.006, 0.115, row_h * 0.92])
                row['prev'].ax.set_position([0.710, y, 0.055, row_h])
                row['textbox'].ax.set_position([0.775, y, 0.135, row_h])
                row['next'].ax.set_position([0.922, y, 0.055, row_h])
                if row.get('label_text') is not None:
                    row['label_text'].set_fontsize(max(6.5, 9.6 * scale))
                self._set_button_font(row['prev'], max(6.5, 9.0 * scale))
                self._set_button_font(row['next'], max(6.5, 9.0 * scale))
                self._set_textbox_font(row['textbox'], max(6.5, 8.8 * scale))
            self.status_text.set_fontsize(max(5.8, 7.6 * scale))
            self.status_text.set_clip_on(True)
            self.fig.suptitle(self._field_window_title(), fontsize=max(9, 13 * scale), weight='bold', y=0.985)
        except Exception:
            pass

    def _on_resize_keep_controls_readable(self, _event=None):
        self._apply_responsive_layout()
        try:
            self.fig.canvas.draw_idle()
        except Exception:
            pass

    def _make_step_controls(self, label, y, prev_callback, next_callback, value_attr, submit_callback=None):
        ax_label = self.fig.add_axes([0.600, y + 0.006, 0.115, 0.048])
        ax_label.axis("off")
        label_text = ax_label.text(0.0, 0.5, label, va="center", ha="left", fontsize=9.6, weight="bold")

        ax_prev = self.fig.add_axes([0.710, y, 0.055, 0.052])
        ax_value = self.fig.add_axes([0.775, y, 0.135, 0.052])
        ax_next = self.fig.add_axes([0.922, y, 0.055, 0.052])

        btn_prev = Button(ax_prev, "<")
        btn_next = Button(ax_next, ">")
        btn_prev.on_clicked(prev_callback)
        btn_next.on_clicked(next_callback)

        # Editable value box: type a desired value and press Enter.
        # The viewer jumps to the closest available sweep value.
        text_box = FocusSafeTextBox(ax_value, "", initial="")
        if submit_callback is not None:
            text_box.on_submit(submit_callback)

        self._control_rows.append({
            "label": label, "label_ax": ax_label, "label_text": label_text,
            "prev": btn_prev, "textbox": text_box, "next": btn_next,
        })
        setattr(self, f"btn_prev_{label.lower()}", btn_prev)
        setattr(self, f"btn_next_{label.lower()}", btn_next)
        setattr(self, value_attr, text_box)

    def _step_index(self, current, delta, n_values):
        if n_values <= 1:
            return 0
        return (current + delta) % n_values

    def _nearest_index(self, values, requested_value):
        values = np.array(values, dtype=float)
        if values.size == 0:
            return 0
        return int(np.argmin(np.abs(values - float(requested_value))))

    def _parse_float_from_text(self, text, unit_scale=1.0):
        """Parse values like '1550', '1550 nm', '1.55 um', or '193.4 THz'."""
        cleaned = str(text).strip().lower()
        for token in ["nm", "um", "µm", "thz", "mode", "m"]:
            cleaned = cleaned.replace(token, "")
        cleaned = cleaned.replace(",", ".").strip()
        return float(cleaned) * float(unit_scale)

    def _set_textbox_value_safely(self, textbox, text):
        # Prefer set_val with callbacks temporarily disabled.  This keeps the
        # internal TextBox state consistent without accidentally calling submit
        # callbacks while update_plot refreshes labels.
        text = str(text)
        try:
            old_eventson = getattr(textbox, "eventson", True)
            textbox.eventson = False
            textbox.set_val(text)
            textbox.eventson = old_eventson
        except Exception:
            try:
                textbox.text_disp.set_text(text)
                textbox.text = text
            except Exception:
                pass

    def _read_textbox_value(self, textbox):
        return str(getattr(textbox, "text", "")).strip()

    def _is_all_text(self, text):
        return str(text).strip().lower() in {"all", "a", "*"}

    def _material_box_text(self):
        # Match the numerical-results viewer: show the full material stack in
        # the editable box, not only system number.  The user can still type
        # a number, part of the material name, or press the arrow buttons.
        return self.label

    def _field_window_title(self):
        return (
            f"{self.label} | Electrical field profile\n"
            f"{self.core_name} (core) - "
            f"{self.substrate_name} (base clad) - "
            f"{self.top_name} (top clad)"
        )

    def _refresh_figure_titles(self):
        try:
            self.fig.suptitle(self._field_window_title(), fontsize=13, weight="bold", y=0.985)
        except Exception:
            pass
        try:
            self.fig.canvas.manager.set_window_title(f"{self.label} | Electrical field profile")
        except Exception:
            pass

    def _switch_material_context_preserving_selectors(self, new_index):
        # Keep the user's current width/thickness/wavelength/mode choices when
        # switching material systems by snapping to the closest available value
        # in the new material system instead of resetting all selectors.
        old_width = float(self.widths[self.iw]) if len(getattr(self, "widths", [])) else None
        old_thickness = float(self.thicknesses[self.it]) if len(getattr(self, "thicknesses", [])) else None
        old_wavelength = float(self.wavelengths[self.il]) if len(getattr(self, "wavelengths", [])) else None
        old_mode = int(self.modes[self.im]) if len(getattr(self, "modes", [])) else None

        self.isys = min(max(int(new_index), 0), len(self.material_contexts) - 1)
        self.all_material_systems = False
        self._load_current_material_context(reset_indices=False)

        if old_width is not None and len(self.widths):
            self.iw = self._nearest_index(self.widths, old_width)
        if old_thickness is not None and len(self.thicknesses):
            self.it = self._nearest_index(self.thicknesses, old_thickness)
        if old_wavelength is not None and len(self.wavelengths):
            self.il = self._nearest_index(self.wavelengths, old_wavelength)
        if old_mode is not None and len(self.modes):
            self.im = self._nearest_index(self.modes, old_mode)

    def _apply_material_system_text_no_draw(self, text):
        raw = str(text).strip()
        if raw == "":
            return
        if self._is_all_text(raw):
            self.all_material_systems = True
            return
        try:
            idx = int(round(float(raw))) - 1
            idx = min(max(idx, 0), len(self.material_contexts) - 1)
        except Exception:
            lowered = raw.lower()
            matches = [i for i, label in enumerate(self.material_labels) if lowered in label.lower()]
            idx = matches[0] if matches else self.isys
        if idx != self.isys or getattr(self, "all_material_systems", False):
            self.all_material_systems = False
            self._switch_material_context_preserving_selectors(idx)

    def _apply_width_text_no_draw(self, text):
        raw = str(text).strip()
        if raw == "":
            return
        try:
            self.iw = self._nearest_index(self.widths, self._parse_float_from_text(raw))
        except Exception:
            pass

    def _apply_thickness_text_no_draw(self, text):
        raw = str(text).strip()
        if raw == "":
            return
        try:
            self.it = self._nearest_index(self.thicknesses, self._parse_float_from_text(raw))
        except Exception:
            pass

    def _apply_wavelength_text_no_draw(self, text):
        raw = str(text).strip().lower()
        if raw == "":
            return
        try:
            val = self._parse_float_from_text(raw)
            # Internal sweep wavelengths are in um. If the user types a big number
            # or explicitly writes nm, interpret it as nm and convert to um.
            if "nm" in raw or val > 20.0:
                val = val / 1000.0
            self.il = self._nearest_index(self.wavelengths, val)
        except Exception:
            pass

    def _apply_mode_text_no_draw(self, text):
        raw = str(text).strip()
        if raw == "":
            return
        try:
            val = int(round(self._parse_float_from_text(raw)))
            val = min(max(val, int(np.min(self.modes))), int(np.max(self.modes)))
            self.im = int(np.where(self.modes == val)[0][0])
        except Exception:
            pass

    def apply_all_profile_textbox_values(self, _event=None):
        # Legacy helper kept for compatibility.  The Apply button was removed;
        # normal operation is now: type in a box and press Enter.
        material_txt = self._read_textbox_value(self.material_system_value_text)
        width_txt = self._read_textbox_value(self.width_value_text)
        thickness_txt = self._read_textbox_value(self.thickness_value_text)
        wavelength_txt = self._read_textbox_value(self.wavelength_value_text)
        mode_txt = self._read_textbox_value(self.mode_value_text)

        self._apply_material_system_text_no_draw(material_txt)
        self._apply_width_text_no_draw(width_txt)
        self._apply_thickness_text_no_draw(thickness_txt)
        self._apply_wavelength_text_no_draw(wavelength_txt)
        self._apply_mode_text_no_draw(mode_txt)
        self.update_plot(None)

    def on_submit_width(self, text):
        self._apply_width_text_no_draw(text)
        self.update_plot(None)

    def on_submit_thickness(self, text):
        self._apply_thickness_text_no_draw(text)
        self.update_plot(None)

    def on_submit_wavelength(self, text):
        self._apply_wavelength_text_no_draw(text)
        self.update_plot(None)

    def on_submit_mode(self, text):
        self._apply_mode_text_no_draw(text)
        self.update_plot(None)

    def on_prev_width(self, _event):
        self.iw = self._step_index(self.iw, -1, len(self.widths))
        self.update_plot(None)

    def on_next_width(self, _event):
        self.iw = self._step_index(self.iw, 1, len(self.widths))
        self.update_plot(None)

    def on_prev_thickness(self, _event):
        self.it = self._step_index(self.it, -1, len(self.thicknesses))
        self.update_plot(None)

    def on_next_thickness(self, _event):
        self.it = self._step_index(self.it, 1, len(self.thicknesses))
        self.update_plot(None)

    def on_prev_wavelength(self, _event):
        self.il = self._step_index(self.il, -1, len(self.wavelengths))
        self.update_plot(None)

    def on_next_wavelength(self, _event):
        self.il = self._step_index(self.il, 1, len(self.wavelengths))
        self.update_plot(None)

    def on_prev_mode(self, _event):
        self.im = self._step_index(self.im, -1, len(self.modes))
        self.update_plot(None)

    def on_next_mode(self, _event):
        self.im = self._step_index(self.im, 1, len(self.modes))
        self.update_plot(None)

    def current_selection(self):
        return {
            "width_nm": float(self.widths[self.iw]),
            "thickness_nm": float(self.thicknesses[self.it]),
            "wavelength_um": float(self.wavelengths[self.il]),
            "mode": int(self.modes[self.im]),
            "material_system": self.material_labels[self.isys],
        }

    def _clip_curve_to_x_axis_window(self, x, y):
        """Return only points inside the typed X-axis window, when one exists.

        This makes the axis boxes behave consistently for neff, beta, beta1,
        and beta2, including Width=All / Thickness=All plots.  Matplotlib xlim
        should already crop visually, but explicitly clipping before plotting
        avoids autoscale/legend/redraw side effects on some TkAgg/WSL setups.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.size == 0 or y.size == 0:
            return x, y
        xlo, _xstep, xhi = self._axis_min_step_max("x")
        if xlo is None or xhi is None:
            return x, y
        keep = np.isfinite(x) & np.isfinite(y) & (x >= min(xlo, xhi)) & (x <= max(xlo, xhi))
        if not np.any(keep):
            return x[:0], y[:0]
        return x[keep], y[keep]

    def _robust_autoscale_for_all_dispersion(self, plotted_y_values, quantity):
        """Use a percentile y-window for All beta1/beta2 when Y boxes are auto.

        Raw numerical differentiation can generate edge spikes, especially when
        beta1/beta2 is computed live from short test sweeps.  If the user has
        not typed a Y min/max, this keeps the All-geometry view readable while
        preserving manual Y-axis control when boxes are filled.
        """
        ylo, _ystep, yhi = self._axis_min_step_max("y")
        if ylo is not None and yhi is not None:
            return
        if quantity not in {"beta1", "beta2"}:
            return
        if len(plotted_y_values) == 0:
            return
        vals = np.concatenate([np.asarray(v, dtype=float).ravel() for v in plotted_y_values if len(v) > 0])
        vals = vals[np.isfinite(vals)]
        if vals.size < 5:
            return
        lo = float(np.nanpercentile(vals, 1.0))
        hi = float(np.nanpercentile(vals, 99.0))
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            pad = 0.06 * (hi - lo)
            self.ax_plot.set_ylim(lo - pad, hi + pad)

    def update_plot(self, _event):
        self._refresh_figure_titles()
        sel = self.current_selection()
        width_um = sel["width_nm"] / 1000.0
        thickness_um = sel["thickness_nm"] / 1000.0
        set_active_cell_and_resolution_for_geometry(sel["width_nm"], sel["thickness_nm"])
        wl = sel["wavelength_um"]
        mode = sel["mode"]

        try:
            n_core = interp_checked(self.wl_core, self.n_core_table, wl, self.core_name)
            n_sub = interp_checked(self.wl_sio2, self.n_sio2, wl, self.substrate_name)
            n_top = interp_checked(self.wl_top_clad, self.n_top_clad, wl, self.top_name)
            solved = solve_mode_with_field(wl, n_core, n_sub, n_top, width_um, thickness_um, mode)
        except Exception as exc:
            self.ax_field.clear()
            self.ax_field.text(0.5, 0.5, f"GUI update failed:\n{exc}", ha="center", va="center")
            self.ax_field.set_axis_off()
            self.status_text.set_text(str(exc))
            self.fig.canvas.draw_idle()
            return

        eps = solved["epsilon"]
        intensity = solved["intensity"]
        vx = solved["vx"]
        vy = solved["vy"]
        neff = solved["neff"]

        x = np.linspace(-SX_UM / 2, SX_UM / 2, intensity.shape[1])
        y = np.linspace(-SY_UM / 2, SY_UM / 2, intensity.shape[0])
        xx, yy = np.meshgrid(x, y)

        self.ax_field.clear()
        self.im_artist = self.ax_field.imshow(
            intensity,
            origin="lower",
            extent=[x.min(), x.max(), y.min(), y.max()],
            aspect="equal",
            cmap=self.cmap,
            interpolation="bilinear",
        )

        eps_boundary = np.where(eps > 1.05, 1.0, 0.0)
        self.ax_field.contour(
            x,
            y,
            eps_boundary,
            levels=[0.5],
            linewidths=1.2,
        )

        self.ax_field.quiver(
            xx[::QUIVER_STRIDE, ::QUIVER_STRIDE],
            yy[::QUIVER_STRIDE, ::QUIVER_STRIDE],
            vx[::QUIVER_STRIDE, ::QUIVER_STRIDE],
            vy[::QUIVER_STRIDE, ::QUIVER_STRIDE],
            pivot="mid",
            angles="xy",
            scale_units="xy",
            scale=QUIVER_SCALE,
            width=QUIVER_WIDTH,
        )

        wg_x0 = -width_um / 2
        core_bottom_y, core_top_y = core_y_bounds_um(thickness_um)
        wg_y0 = core_bottom_y
        substrate_height, substrate_center_y = substrate_block_geometry_um(thickness_um)
        self.ax_field.add_patch(
            plt.Rectangle(
                (wg_x0, wg_y0),
                width_um,
                thickness_um,
                fill=False,
                linewidth=1.5,
            )
        )
        if substrate_height > 0:
            self.ax_field.add_patch(
                plt.Rectangle(
                    (-SX_UM / 2, -SY_UM / 2),
                    SX_UM,
                    substrate_height,
                    fill=False,
                    linewidth=1.0,
                    linestyle="--",
                )
            )

        mode_order_label = solved.get("mode_order_guess", "Unknown")
        pol_label = guess_mode_type_from_ex_ey_ratio(
            solved.get("frac_ex_core", np.nan),
            solved.get("frac_ey_core", np.nan),
            threshold=MODE_TYPE_RATIO_THRESHOLD,
        )
        guidance_label = solved.get("guidance_class", "unknown")

        self.ax_field.set_title(
            f"{self.label} | Normalized |E|\n"
            f"Mode {mode}: {guidance_label}, {mode_order_label}-like",
            fontsize=max(8.5, 13 * self._responsive_scale()),
            weight="bold",
        )
        self.ax_field.set_xlabel("x [µm]")
        self.ax_field.set_ylabel("y [µm]")
        self.ax_field.set_xlim(-SX_UM / 2, SX_UM / 2)
        self.ax_field.set_ylim(-SY_UM / 2, SY_UM / 2)

        if getattr(self, "cbar", None) is None:
            self.cbar = self.fig.colorbar(self.im_artist, ax=self.ax_field, fraction=0.046, pad=0.02)
            self.cbar.set_label("Normalized |E|")
        else:
            try:
                self.cbar.update_normal(self.im_artist)
            except Exception:
                pass

        if hasattr(self, "material_system_value_text"):
            self._set_textbox_value_safely(self.material_system_value_text, self._material_box_text())
        self._set_textbox_value_safely(self.width_value_text, f"{sel['width_nm']:.0f}")
        self._set_textbox_value_safely(self.thickness_value_text, f"{sel['thickness_nm']:.0f}")
        self._set_textbox_value_safely(self.wavelength_value_text, f"{wl*1000:.1f}")
        self._set_textbox_value_safely(self.mode_value_text, f"{mode}")

        summary = (
            f"Input file\n"
            f"----------\n"
            f"{get_input_simulation_file_name()}\n"
            f"\n"
            f"Selection\n"
            f"---------\n"
            f"system     = {self.isys + 1}/{len(self.material_contexts)} {sel['material_system']}\n"
            f"width      = {sel['width_nm']:.0f} nm\n"
            f"thickness  = {sel['thickness_nm']:.0f} nm\n"
            f"wavelength = {wl*1000:.1f} nm\n"
            f"mode       = {mode} (neff-sorted)\n"
            f"raw band   = {solved.get('raw_mpb_band', 'n/a')}\n"
            f"\n"
            f"Materials\n"
            f"---------\n"
            f"core       = {self.core_name}\n"
            f"substrate  = {self.substrate_name}\n"
            f"top clad   = {self.top_name}\n"
            f"n_core     = {n_core:.6f}\n"
            f"n_sub      = {n_sub:.6f}\n"
            f"n_top      = {n_top:.6f}\n"
            f"n_eff      = {neff:.6f}\n"
            f"Aeff       = {solved['Aeff_um2']:.6f} um^2\n"
            f"\n"
            f"Mode classification\n"
            f"-------------------\n"
            f"pol class  = {pol_label}\n"
            f"lobe class = {mode_order_label}\n"
            f"lobes      = {solved.get('lobe_count_total', np.nan)} total "
            f"(x={solved.get('lobe_count_x', np.nan)}, y={solved.get('lobe_count_y', np.nan)})\n"
            f"orientation= {solved.get('lobe_orientation', 'Unknown')}\n"
            f"component  = {solved.get('dominant_component_for_lobes', 'Unknown')}\n"
            f"\n"
            f"Core polarization\n"
            f"-----------------\n"
            f"angle      = {solved['angle_deg_core']:.2f} deg\n"
            f"frac Ex    = {solved['frac_ex_core']:.3f}\n"
            f"frac Ey    = {solved['frac_ey_core']:.3f}\n"
            f"frac Ez    = {solved['frac_ez_core']:.3f}\n"
            f"Ex/Ey      = {solved['frac_ex_over_ey_core']:.3f}\n"
        )

        self.status_text.set_text(summary)
        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()



class SweepResultsCurveViewer:
    """Interactive numerical-results GUI for neff, beta, beta1, and beta2 curves.

    v40 GUI fixes:
    - Text entry is applied explicitly and should work reliably in the dispersion/numerical-results window.
    - Width, thickness, and mode boxes accept numbers or All.
    - The < and > buttons include All as the final option after the numerical values.
    - X and Y axes each have min / step / max boxes. Min/max control the axis window;
      step controls the plotting grid/tick spacing.
    - Numeric entries snap to the closest simulated value, with exact midpoints choosing the upper value.
    - Geometry plotting now uses only actual simulated (thickness,width) pairs,
      so explicit pair sweeps cannot silently skip/lose widths such as 500 nm.
    - If the preprocessed beta2 CSV is missing/empty because the strict beta2
      post-processing skipped all groups, the GUI computes beta1/beta2 live
      from the full-map CSV so the dispersion window is still usable.
    - With DISPERSION_VIEWER_SHOW_LEAKY_POINTS=True, beta1/beta2 viewer curves
      are recomputed from all finite full-neff points, so leaky-like sections
      remain visible instead of making curves stop abruptly.
    """
    def __init__(self, material_contexts):
        self.material_contexts = material_contexts or []
        self.isys = 0
        self.all_material_systems = False
        self.quantities = ["neff", "beta", "beta1", "beta2"]
        self.iq = 0
        self.all_widths = False
        self.all_thicknesses = False
        self.all_modes = False
        self.x_min_text_value = ""
        self.x_step_text_value = ""
        self.x_max_text_value = ""
        self.y_min_text_value = ""
        self.y_step_text_value = ""
        self.y_max_text_value = ""
        self._in_update_plot = False
        self._load_current_material_context(reset_indices=True)
        self._build_figure()
        self.update_plot(None)

    def _load_current_material_context(self, reset_indices=False):
        ctx = self.material_contexts[self.isys]
        self.current_material_context = ctx
        self.results = sweep_data_to_dataframe(ctx.get("results_df", ctx.get("results", pd.DataFrame())))
        self.beta2_results = sweep_data_to_dataframe(ctx.get("beta2_results", pd.DataFrame()))
        self.label = ctx.get("label", f"system {self.isys + 1}")
        self.material_labels = [c.get("label", f"system {i+1}") for i, c in enumerate(self.material_contexts)]
        # Build the geometry selector from the actual simulated rows.
        # This is safer than treating width and thickness as a full Cartesian
        # grid, because GEOMETRY_SWEEP_MODE="pairs" may contain only explicit
        # valid pairs such as (t=300,w=400), (t=400,w=500), etc.
        self.geometry_pairs_tw = self._extract_geometry_pairs_from_dataframes()
        if self.geometry_pairs_tw:
            self.thicknesses = np.array(sorted({tw[0] for tw in self.geometry_pairs_tw}), dtype=float)
            self.widths = np.array(sorted({tw[1] for tw in self.geometry_pairs_tw}), dtype=float)
        else:
            self.widths = find_unique_sorted(self.results, "width_nm") if "width_nm" in self.results.columns else np.array([])
            self.thicknesses = find_unique_sorted(self.results, "thickness_nm") if "thickness_nm" in self.results.columns else np.array([])

        detected_modes = []
        for col in list(self.results.columns) + list(self.beta2_results.columns):
            m = re.match(r"^neff_mode_(\d+)$", str(col))
            if m:
                detected_modes.append(int(m.group(1)))
        for col in ["mode_index_for_beta2", "mode_index", "mode"]:
            if col in self.beta2_results.columns:
                vals = pd.to_numeric(self.beta2_results[col], errors="coerce")
                detected_modes.extend([int(v) for v in vals.dropna().unique() if v >= 1])
        self.modes = np.array(sorted(set(detected_modes)), dtype=int) if detected_modes else np.arange(1, NUM_MODES + 1, dtype=int)

        if reset_indices or not hasattr(self, "iw"):
            self.iw = 0
            self.it = 0
            self.im = 0
            self.all_widths = False
            self.all_thicknesses = False
            self.all_modes = False
        else:
            self.iw = min(self.iw, max(len(self.widths) - 1, 0))
            self.it = min(self.it, max(len(self.thicknesses) - 1, 0))
            self.im = min(self.im, max(len(self.modes) - 1, 0))

    def _extract_geometry_pairs_from_dataframes(self):
        """Return actual available (thickness_nm, width_nm) pairs from loaded data.

        The dispersion viewer must not assume that every width exists for every
        thickness.  In explicit-pairs sweeps, the valid geometry set is the list
        of simulated pairs only.  Using this list fixes cases where a width such
        as 500 nm is present in the run but disappears from the viewer because
        the code accidentally filters it with the wrong thickness.
        """
        pairs = set()
        for df in [getattr(self, "results", pd.DataFrame()), getattr(self, "beta2_results", pd.DataFrame())]:
            df = sweep_data_to_dataframe(df)
            if df is None or df.empty or "width_nm" not in df.columns or "thickness_nm" not in df.columns:
                continue
            wvals = pd.to_numeric(df["width_nm"], errors="coerce")
            tvals = pd.to_numeric(df["thickness_nm"], errors="coerce")
            valid = np.isfinite(wvals) & np.isfinite(tvals)
            for t, w in zip(tvals[valid], wvals[valid]):
                pairs.add((float(t), float(w)))
        return sorted(pairs, key=lambda tw: (tw[0], tw[1]))

    def _selected_geometry_pairs_for_plot(self):
        """Return actual geometry pairs selected by Width/Thickness/All controls.

        Rules:
        - Width=All, Thickness=All -> all simulated geometry pairs.
        - Width=All, fixed thickness -> all simulated widths at that thickness.
        - Fixed width, Thickness=All -> all simulated thicknesses at that width.
        - Fixed/fixed -> the pair only if it was actually simulated.

        This prevents the old Cartesian-product bug in pair sweeps.
        """
        pairs = list(getattr(self, "geometry_pairs_tw", []))
        if not pairs:
            selected_widths = list(map(float, self.widths)) if self.all_widths else ([float(self.widths[self.iw])] if len(self.widths) else [np.nan])
            selected_thicknesses = list(map(float, self.thicknesses)) if self.all_thicknesses else ([float(self.thicknesses[self.it])] if len(self.thicknesses) else [np.nan])
            return [(float(t), float(w)) for t in selected_thicknesses for w in selected_widths]

        if not self.all_thicknesses and len(self.thicknesses):
            t0 = float(self.thicknesses[self.it])
            pairs = [(t, w) for (t, w) in pairs if np.isclose(t, t0)]
        if not self.all_widths and len(self.widths):
            w0 = float(self.widths[self.iw])
            pairs = [(t, w) for (t, w) in pairs if np.isclose(w, w0)]
        return pairs

    def _geometry_availability_text(self, max_items=18):
        pairs = list(getattr(self, "geometry_pairs_tw", []))
        if not pairs:
            return "geometry pairs = unavailable"
        items = [f"t{t:.0f}/w{w:.0f}" for t, w in pairs[:max_items]]
        suffix = "" if len(pairs) <= max_items else f" ... +{len(pairs)-max_items} more"
        return "geometry pairs = " + ", ".join(items) + suffix

    def _build_figure(self):
        self._control_rows = []
        self._axis_label_rows = []
        self._axis_heading_rows = []
        self._axis_box_rows = []
        self._axis_reset_buttons = []
        self.fig = plt.figure(figsize=(16.8, 9.4))
        self.fig.suptitle(f"{self.label} | Sweep numerical results viewer", fontsize=max(9.5, 14 * self._responsive_scale()), weight="bold", y=0.982)
        self.ax_plot = self.fig.add_axes([0.065, 0.175, 0.630, 0.710])
        self.ax_info = self.fig.add_axes([0.720, 0.610, 0.270, 0.285])
        self.ax_info.axis("off")

        ys = [0.500, 0.430, 0.360, 0.290, 0.220]
        self._make_step_controls("Material", ys[0], self.on_prev_material_system, self.on_next_material_system, "material_system_value_text", self.on_submit_material_system)
        self._make_step_controls("Width", ys[1], self.on_prev_width, self.on_next_width, "width_value_text", self.on_submit_width)
        self._make_step_controls("Thickness", ys[2], self.on_prev_thickness, self.on_next_thickness, "thickness_value_text", self.on_submit_thickness)
        self._make_step_controls("Mode", ys[3], self.on_prev_mode, self.on_next_mode, "mode_value_text", self.on_submit_mode)
        self._make_step_controls("Quantity", ys[4], self.on_prev_quantity, self.on_next_quantity, "quantity_value_text", self.on_submit_quantity)
        self._make_axis_window_controls()

        # Keep all TextBox objects alive and easy to manage.  This also makes
        # focus behaviour more reliable on TkAgg/WSL backends.
        self._all_textboxes = [
            self.material_system_value_text, self.width_value_text,
            self.thickness_value_text, self.mode_value_text, self.quantity_value_text,
            self.x_min_value_text, self.x_step_value_text, self.x_max_value_text,
            self.y_min_value_text, self.y_step_value_text, self.y_max_value_text,
        ]


        self.status_text = self.ax_info.text(
            0.0, 1.0, "", va="top", ha="left", fontsize=7.5,
            family="monospace", linespacing=0.92, transform=self.ax_info.transAxes,
            clip_on=True
        )
        try:
            self.fig.canvas.mpl_connect("resize_event", self._on_resize_keep_controls_readable)
        except Exception:
            pass
        self._apply_responsive_layout()

    def _responsive_scale(self):
        try:
            w, h = self.fig.get_size_inches()
            return max(0.62, min(1.15, min(w / 16.8, h / 9.4)))
        except Exception:
            return 1.0

    def _set_button_font(self, btn, size):
        try:
            btn.label.set_fontsize(size)
        except Exception:
            pass

    def _set_textbox_font(self, tb, size):
        try:
            tb.text_disp.set_fontsize(size)
        except Exception:
            pass
        try:
            tb.label.set_fontsize(size)
        except Exception:
            pass

    def _apply_responsive_layout(self):
        """Adaptive normalized layout for the numerical-results viewer."""
        try:
            w, h = self.fig.get_size_inches()
            scale = self._responsive_scale()
            # Wider windows get a wider plot; shorter windows compress control rows.
            self.ax_plot.set_position([0.065, 0.175, 0.625 if w >= 13 else 0.595, 0.700])
            self.ax_info.set_position([0.720, 0.615, 0.270, 0.275])
            top_y = 0.505
            row_gap = max(0.052, min(0.070, 0.070 * scale))
            row_h = max(0.038, min(0.050, 0.050 * scale))
            for i, row in enumerate(getattr(self, '_control_rows', [])):
                y = top_y - i * row_gap
                row['label_ax'].set_position([0.720, y + 0.006, 0.090, row_h * 0.92])
                row['prev'].ax.set_position([0.812, y, 0.040, row_h])
                row['textbox'].ax.set_position([0.858, y, 0.085, row_h])
                row['next'].ax.set_position([0.949, y, 0.040, row_h])
                if row.get('label_text') is not None:
                    row['label_text'].set_fontsize(max(6.0, 8.9 * scale))
                self._set_button_font(row['prev'], max(6.0, 8.5 * scale))
                self._set_button_font(row['next'], max(6.0, 8.5 * scale))
                self._set_textbox_font(row['textbox'], max(6.0, 8.0 * scale))
            # Axis-control rows are placed below the main controls.
            axis_y = [0.125, 0.060]
            for i, item in enumerate(getattr(self, '_axis_label_rows', [])):
                y = axis_y[i] if i < len(axis_y) else item.get('y', 0.05)
                item['ax'].set_position([0.720, y + 0.006, 0.080, 0.038])
                item['text'].set_fontsize(max(5.8, 8.3 * scale))
            for item in getattr(self, '_axis_heading_rows', []):
                # Keep headings attached to their original normalized x and row.
                item['ax'].set_position([item['x'], item['y'], 0.046, 0.017])
                item['text'].set_fontsize(max(5.2, 7.0 * scale))
            for item in getattr(self, '_axis_box_rows', []):
                item['textbox'].ax.set_position([item['x'], item['y'], 0.046, max(0.036, 0.044 * scale)])
                self._set_textbox_font(item['textbox'], max(5.8, 7.2 * scale))
            for item in getattr(self, '_axis_reset_buttons', []):
                item['button'].ax.set_position([item['x'], item['y'], 0.032, max(0.036, 0.044 * scale)])
                self._set_button_font(item['button'], max(5.4, 7.2 * scale))
            self.status_text.set_fontsize(max(5.2, 7.5 * scale))
            self.status_text.set_clip_on(True)
            self.fig.suptitle(f"{self.label} | Sweep numerical results viewer", fontsize=max(9.5, 14 * scale), weight='bold', y=0.982)
        except Exception:
            pass

    def _on_resize_keep_controls_readable(self, _event=None):
        self._apply_responsive_layout()
        try:
            self.fig.canvas.draw_idle()
        except Exception:
            pass

    def _make_step_controls(self, label, y, prev_callback, next_callback, value_attr, submit_callback=None):
        ax_label = self.fig.add_axes([0.720, y + 0.006, 0.090, 0.046])
        ax_label.axis("off")
        label_text = ax_label.text(0.0, 0.5, label, va="center", ha="left", fontsize=8.9, weight="bold")
        ax_prev = self.fig.add_axes([0.812, y, 0.040, 0.050])
        ax_value = self.fig.add_axes([0.858, y, 0.085, 0.050])
        ax_next = self.fig.add_axes([0.949, y, 0.040, 0.050])
        btn_prev = Button(ax_prev, "<")
        btn_next = Button(ax_next, ">")
        btn_prev.on_clicked(prev_callback)
        btn_next.on_clicked(next_callback)
        text_box = FocusSafeTextBox(ax_value, "", initial="")
        if submit_callback is not None:
            text_box.on_submit(submit_callback)
        self._control_rows.append({
            "label": label, "label_ax": ax_label, "label_text": label_text,
            "prev": btn_prev, "textbox": text_box, "next": btn_next,
        })
        setattr(self, f"btn_prev_curve_{label.lower()}", btn_prev)
        setattr(self, f"btn_next_curve_{label.lower()}", btn_next)
        setattr(self, value_attr, text_box)

    def _make_axis_window_controls(self):
        # Each axis has one clean row with three independent boxes:
        # min | step | max.  The labels are outside the boxes, because labels
        # inside Matplotlib TextBox widgets can steal space and make editing
        # unreliable on some WSL/TkAgg setups.
        self._axis_label(0.130, "X axis [nm]")
        self._small_axis_heading(0.805, 0.176, "min")
        self._small_axis_heading(0.858, 0.176, "step")
        self._small_axis_heading(0.911, 0.176, "max")
        self.x_min_value_text = self._axis_box(0.805, 0.130, self.on_submit_x_min)
        self.x_step_value_text = self._axis_box(0.858, 0.130, self.on_submit_x_step)
        self.x_max_value_text = self._axis_box(0.911, 0.130, self.on_submit_x_max)
        self.btn_reset_x_axis = self._axis_reset_button(0.963, 0.130, self.on_reset_x_axis)

        self._axis_label(0.068, "Y axis")
        self._small_axis_heading(0.805, 0.114, "min")
        self._small_axis_heading(0.858, 0.114, "step")
        self._small_axis_heading(0.911, 0.114, "max")
        self.y_min_value_text = self._axis_box(0.805, 0.068, self.on_submit_y_min)
        self.y_step_value_text = self._axis_box(0.858, 0.068, self.on_submit_y_step)
        self.y_max_value_text = self._axis_box(0.911, 0.068, self.on_submit_y_max)
        self.btn_reset_y_axis = self._axis_reset_button(0.963, 0.068, self.on_reset_y_axis)

    def _axis_label(self, y, text):
        ax = self.fig.add_axes([0.720, y + 0.006, 0.080, 0.040])
        ax.axis("off")
        text_artist = ax.text(0.0, 0.5, text, va="center", ha="left", fontsize=8.3, weight="bold")
        self._axis_label_rows.append({"ax": ax, "text": text_artist, "y": y})

    def _small_axis_heading(self, x, y, text):
        ax = self.fig.add_axes([x, y, 0.046, 0.018])
        ax.axis("off")
        text_artist = ax.text(0.5, 0.5, text, va="center", ha="center", fontsize=7.0)
        self._axis_heading_rows.append({"ax": ax, "text": text_artist, "x": x, "y": y})

    def _axis_box(self, x, y, callback):
        ax = self.fig.add_axes([x, y, 0.046, 0.044])
        tb = FocusSafeTextBox(ax, "", initial="")
        tb.on_submit(callback)
        self._axis_box_rows.append({"textbox": tb, "x": x, "y": y})
        return tb

    def _axis_reset_button(self, x, y, callback):
        ax = self.fig.add_axes([x, y, 0.032, 0.044])
        btn = Button(ax, "reset")
        try:
            btn.label.set_fontsize(7.2)
        except Exception:
            pass
        btn.on_clicked(callback)
        self._axis_reset_buttons.append({"button": btn, "x": x, "y": y})
        return btn

    def _step_index(self, current, delta, n_values):
        if n_values <= 1:
            return 0
        return (current + delta) % n_values

    def _nearest_index(self, values, requested_value):
        """Nearest index with deterministic exact-half handling: choose upper value."""
        values = np.array(values, dtype=float)
        if values.size == 0:
            return 0
        requested_value = float(requested_value)
        distances = np.abs(values - requested_value)
        min_dist = np.nanmin(distances)
        tied = np.where(np.isclose(distances, min_dist, rtol=0.0, atol=1e-12))[0]
        if len(tied) > 1:
            above = [i for i in tied if values[i] >= requested_value]
            return int(above[0] if above else tied[-1])
        return int(tied[0])

    def _parse_float_from_text(self, text):
        cleaned = str(text).strip().lower()
        for token in ["nm", "um", "µm", "thz", "mode", "m"]:
            cleaned = cleaned.replace(token, "")
        cleaned = cleaned.replace(",", ".").strip()
        return float(cleaned)

    def _parse_optional_float(self, text):
        raw = str(text).strip().lower()
        if raw in {"", "auto", "autoscale", "none", "reset"}:
            return None
        try:
            return self._parse_float_from_text(raw)
        except Exception:
            return None

    def _axis_min_step_max(self, axis):
        if axis == "x":
            mn = self._parse_optional_float(self.x_min_text_value)
            step = self._parse_optional_float(self.x_step_text_value)
            mx = self._parse_optional_float(self.x_max_text_value)
        else:
            mn = self._parse_optional_float(self.y_min_text_value)
            step = self._parse_optional_float(self.y_step_text_value)
            mx = self._parse_optional_float(self.y_max_text_value)
        if mn is not None and mx is not None and np.isfinite(mn) and np.isfinite(mx) and not np.isclose(mn, mx):
            lo, hi = (mn, mx) if mn < mx else (mx, mn)
        else:
            lo, hi = None, None
        if step is not None and np.isfinite(step) and step > 0:
            st = float(step)
        else:
            st = None
        return lo, st, hi

    def _apply_axis_controls(self):
        xlo, xstep, xhi = self._axis_min_step_max("x")
        ylo, ystep, yhi = self._axis_min_step_max("y")
        if xlo is not None and xhi is not None:
            self.ax_plot.set_xlim(xlo, xhi)
            if xstep is not None:
                self.ax_plot.set_xticks(self._safe_ticks(xlo, xhi, xstep))
        elif xstep is not None:
            xlo0, xhi0 = self.ax_plot.get_xlim()
            self.ax_plot.set_xticks(self._safe_ticks(xlo0, xhi0, xstep))
        if ylo is not None and yhi is not None:
            self.ax_plot.set_ylim(ylo, yhi)
            if ystep is not None:
                self.ax_plot.set_yticks(self._safe_ticks(ylo, yhi, ystep))
        elif ystep is not None:
            ylo0, yhi0 = self.ax_plot.get_ylim()
            self.ax_plot.set_yticks(self._safe_ticks(ylo0, yhi0, ystep))

    def _safe_ticks(self, lo, hi, step):
        lo, hi, step = float(lo), float(hi), abs(float(step))
        if step <= 0 or not np.isfinite(step) or not np.isfinite(lo) or not np.isfinite(hi):
            return None
        if hi < lo:
            lo, hi = hi, lo
        n_ticks = int(np.floor((hi - lo) / step)) + 1
        if n_ticks > 300:
            n_ticks = 300
            step = (hi - lo) / max(n_ticks - 1, 1)
        ticks = lo + step * np.arange(max(n_ticks, 1), dtype=float)
        if len(ticks) == 0 or ticks[-1] < hi - 1e-12:
            ticks = np.append(ticks, hi)
        return ticks

    def _is_all_text(self, text):
        return str(text).strip().lower() in {"all", "a", "*"}

    def _results_window_title(self):
        material_title = "All material systems" if getattr(self, "all_material_systems", False) else self.label
        return f"{material_title} | Sweep numerical results viewer"

    def _refresh_figure_titles(self):
        try:
            self.fig.suptitle(self._results_window_title(), fontsize=14, weight="bold", y=0.98)
        except Exception:
            pass
        try:
            self.fig.canvas.manager.set_window_title(self._results_window_title())
        except Exception:
            pass

    def _set_textbox_value_safely(self, textbox, text):
        # Update displayed values without firing submit callbacks and without
        # stealing focus from a TextBox in the other Matplotlib window.
        text = str(text)
        try:
            old_eventson = getattr(textbox, "eventson", True)
            textbox.eventson = False
            textbox.set_val(text)
            textbox.eventson = old_eventson
        except Exception:
            try:
                textbox.text_disp.set_text(text)
                # TextBox.text is a property in recent Matplotlib versions.
            except Exception:
                pass

    def _read_textbox_value(self, textbox):
        # Matplotlib's TextBox stores the committed value in .text.  Reading this
        # once at the beginning of Apply avoids the old bug where the first
        # callback refreshed the figure and overwrote the remaining boxes.
        return str(getattr(textbox, "text", "")).strip()

    def _cycle_all_selector(self, index_attr, all_attr, values, delta):
        n = len(values)
        if n <= 0:
            setattr(self, index_attr, 0)
            setattr(self, all_attr, False)
            return
        # positions 0..n-1 are numeric values, position n is All.
        pos = n if getattr(self, all_attr) else int(getattr(self, index_attr))
        pos = (pos + int(delta)) % (n + 1)
        if pos == n:
            setattr(self, all_attr, True)
        else:
            setattr(self, all_attr, False)
            setattr(self, index_attr, pos)

    def _capture_selector_values(self):
        """Keep the user's width/thickness/mode choices when switching material systems."""
        return {
            "all_widths": bool(getattr(self, "all_widths", False)),
            "all_thicknesses": bool(getattr(self, "all_thicknesses", False)),
            "all_modes": bool(getattr(self, "all_modes", False)),
            "width": None if getattr(self, "all_widths", False) or len(getattr(self, "widths", [])) == 0 else float(self.widths[self.iw]),
            "thickness": None if getattr(self, "all_thicknesses", False) or len(getattr(self, "thicknesses", [])) == 0 else float(self.thicknesses[self.it]),
            "mode": None if getattr(self, "all_modes", False) or len(getattr(self, "modes", [])) == 0 else float(self.modes[self.im]),
        }

    def _restore_selector_values(self, saved):
        if not saved:
            return
        self.all_widths = bool(saved.get("all_widths", False))
        self.all_thicknesses = bool(saved.get("all_thicknesses", False))
        self.all_modes = bool(saved.get("all_modes", False))
        if saved.get("width") is not None and len(self.widths):
            self.iw = self._nearest_index(self.widths, saved["width"])
        if saved.get("thickness") is not None and len(self.thicknesses):
            self.it = self._nearest_index(self.thicknesses, saved["thickness"])
        if saved.get("mode") is not None and len(self.modes):
            self.im = self._nearest_index(self.modes, saved["mode"])

    def _switch_material_context_preserving_selectors(self, new_index):
        saved = self._capture_selector_values()
        self.isys = int(min(max(new_index, 0), len(self.material_contexts) - 1))
        self._load_current_material_context(reset_indices=False)
        self._restore_selector_values(saved)

    def on_prev_material_system(self, _event):
        self._cycle_all_selector("isys", "all_material_systems", self.material_contexts, -1)
        if not self.all_material_systems:
            self._switch_material_context_preserving_selectors(self.isys)
        self.update_plot(None)

    def on_next_material_system(self, _event):
        self._cycle_all_selector("isys", "all_material_systems", self.material_contexts, 1)
        if not self.all_material_systems:
            self._switch_material_context_preserving_selectors(self.isys)
        self.update_plot(None)

    def on_submit_material_system(self, text):
        if self._in_update_plot:
            return
        raw = str(text).strip()
        if self._is_all_text(raw):
            self.all_material_systems = True
            self.update_plot(None)
            return
        try:
            idx = int(round(float(raw))) - 1
            idx = min(max(idx, 0), len(self.material_contexts) - 1)
        except Exception:
            lowered = raw.lower()
            matches = [i for i, label in enumerate(self.material_labels) if lowered in label.lower()]
            idx = matches[0] if matches else self.isys
        self.all_material_systems = False
        self._switch_material_context_preserving_selectors(idx)
        self.update_plot(None)

    def on_prev_width(self, _event):
        self._cycle_all_selector("iw", "all_widths", self.widths, -1)
        self.update_plot(None)

    def on_next_width(self, _event):
        self._cycle_all_selector("iw", "all_widths", self.widths, 1)
        self.update_plot(None)

    def on_prev_thickness(self, _event):
        self._cycle_all_selector("it", "all_thicknesses", self.thicknesses, -1)
        self.update_plot(None)

    def on_next_thickness(self, _event):
        self._cycle_all_selector("it", "all_thicknesses", self.thicknesses, 1)
        self.update_plot(None)

    def on_prev_mode(self, _event):
        self._cycle_all_selector("im", "all_modes", self.modes, -1)
        self.update_plot(None)

    def on_next_mode(self, _event):
        self._cycle_all_selector("im", "all_modes", self.modes, 1)
        self.update_plot(None)

    def on_prev_quantity(self, _event):
        self.iq = self._step_index(self.iq, -1, len(self.quantities))
        self.update_plot(None)

    def on_next_quantity(self, _event):
        self.iq = self._step_index(self.iq, 1, len(self.quantities))
        self.update_plot(None)

    def on_submit_width(self, text):
        if self._in_update_plot:
            return
        self._apply_width_text_no_draw(text)
        self.update_plot(None)

    def on_submit_thickness(self, text):
        if self._in_update_plot:
            return
        self._apply_thickness_text_no_draw(text)
        self.update_plot(None)

    def on_submit_mode(self, text):
        if self._in_update_plot:
            return
        self._apply_mode_text_no_draw(text)
        self.update_plot(None)

    def on_submit_quantity(self, text):
        if self._in_update_plot:
            return
        self._apply_quantity_text_no_draw(text)
        self.update_plot(None)

    def on_submit_x_min(self, text):
        if self._in_update_plot:
            return
        self.x_min_text_value = str(text).strip()
        self.update_plot(None)

    def on_submit_x_step(self, text):
        if self._in_update_plot:
            return
        self.x_step_text_value = str(text).strip()
        self.update_plot(None)

    def on_submit_x_max(self, text):
        if self._in_update_plot:
            return
        self.x_max_text_value = str(text).strip()
        self.update_plot(None)

    def on_submit_y_min(self, text):
        if self._in_update_plot:
            return
        self.y_min_text_value = str(text).strip()
        self.update_plot(None)

    def on_submit_y_step(self, text):
        if self._in_update_plot:
            return
        self.y_step_text_value = str(text).strip()
        self.update_plot(None)

    def on_submit_y_max(self, text):
        if self._in_update_plot:
            return
        self.y_max_text_value = str(text).strip()
        self.update_plot(None)

    def on_reset_x_axis(self, _event=None):
        self.x_min_text_value = ""
        self.x_step_text_value = ""
        self.x_max_text_value = ""
        self.update_plot(None)

    def on_reset_y_axis(self, _event=None):
        self.y_min_text_value = ""
        self.y_step_text_value = ""
        self.y_max_text_value = ""
        self.update_plot(None)

    def _apply_material_system_text_no_draw(self, text):
        raw = str(text).strip()
        if raw == "":
            return
        if self._is_all_text(raw):
            self.all_material_systems = True
            return
        try:
            idx = int(round(float(raw))) - 1
            idx = min(max(idx, 0), len(self.material_contexts) - 1)
        except Exception:
            lowered = raw.lower()
            matches = [i for i, label in enumerate(self.material_labels) if lowered in label.lower()]
            idx = matches[0] if matches else self.isys
        if idx != self.isys or getattr(self, "all_material_systems", False):
            self.all_material_systems = False
            self._switch_material_context_preserving_selectors(idx)

    def _apply_width_text_no_draw(self, text):
        raw = str(text).strip()
        if raw == "":
            return
        if self._is_all_text(raw):
            self.all_widths = True
        else:
            try:
                self.iw = self._nearest_index(self.widths, self._parse_float_from_text(raw))
                self.all_widths = False
            except Exception:
                pass

    def _apply_thickness_text_no_draw(self, text):
        raw = str(text).strip()
        if raw == "":
            return
        if self._is_all_text(raw):
            self.all_thicknesses = True
        else:
            try:
                self.it = self._nearest_index(self.thicknesses, self._parse_float_from_text(raw))
                self.all_thicknesses = False
            except Exception:
                pass

    def _apply_mode_text_no_draw(self, text):
        raw = str(text).strip()
        if raw == "":
            return
        if self._is_all_text(raw):
            self.all_modes = True
        else:
            try:
                self.im = self._nearest_index(self.modes, self._parse_float_from_text(raw))
                self.all_modes = False
            except Exception:
                pass

    def _apply_quantity_text_no_draw(self, text):
        raw = str(text).strip().lower()
        if raw == "":
            return
        matches = [i for i, q in enumerate(self.quantities) if raw in q.lower()]
        if matches:
            self.iq = matches[0]

    def apply_all_textbox_values(self, _event=None):
        # Legacy helper kept for compatibility.  The Apply button was removed;
        # normal operation is now: type in a box and press Enter.
        material_txt = self._read_textbox_value(self.material_system_value_text)
        width_txt = self._read_textbox_value(self.width_value_text)
        thickness_txt = self._read_textbox_value(self.thickness_value_text)
        mode_txt = self._read_textbox_value(self.mode_value_text)
        quantity_txt = self._read_textbox_value(self.quantity_value_text)
        x_min_txt = self._read_textbox_value(self.x_min_value_text)
        x_step_txt = self._read_textbox_value(self.x_step_value_text)
        x_max_txt = self._read_textbox_value(self.x_max_value_text)
        y_min_txt = self._read_textbox_value(self.y_min_value_text)
        y_step_txt = self._read_textbox_value(self.y_step_value_text)
        y_max_txt = self._read_textbox_value(self.y_max_value_text)

        self._apply_material_system_text_no_draw(material_txt)
        self._apply_width_text_no_draw(width_txt)
        self._apply_thickness_text_no_draw(thickness_txt)
        self._apply_mode_text_no_draw(mode_txt)
        self._apply_quantity_text_no_draw(quantity_txt)

        self.x_min_text_value = x_min_txt
        self.x_step_text_value = x_step_txt
        self.x_max_text_value = x_max_txt
        self.y_min_text_value = y_min_txt
        self.y_step_text_value = y_step_txt
        self.y_max_text_value = y_max_txt
        self.update_plot(None)

    def _full_results_curve(self, width, thickness, mode, quantity):
        df = self.results.copy()
        if df.empty:
            return None, None, "No full-map results available."
        if "width_nm" not in df.columns or "thickness_nm" not in df.columns or "wavelength_um" not in df.columns:
            return None, None, "Full-neff CSV is missing width/thickness/wavelength columns."
        df = df[(np.isclose(pd.to_numeric(df["width_nm"], errors="coerce"), width)) & (np.isclose(pd.to_numeric(df["thickness_nm"], errors="coerce"), thickness))]
        if df.empty:
            return None, None, "No points for this width/thickness."
        if quantity == "neff":
            candidates = [f"neff_mode_{int(mode)}", "neff"]
            ylabel = "n_eff"
        else:
            candidates = [f"beta_mode_{int(mode)}_rad_per_m", f"beta_mode_{int(mode)}", "beta_rad_per_m", "beta"]
            ylabel = "β [rad/m]"
        y_col = next((c for c in candidates if c in df.columns), None)
        if y_col is None:
            return None, None, f"No column found for {quantity}, mode {int(mode)}."
        x = pd.to_numeric(df["wavelength_um"], errors="coerce").to_numpy(dtype=float) * 1000.0
        y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        if not np.any(valid):
            return None, None, f"No finite data in column '{y_col}'."
        x = x[valid]
        y = y[valid]
        order = np.argsort(x)
        return x[order], y[order], ylabel

    def _live_beta1_beta2_curve_from_full_results(self, width, thickness, mode, quantity):
        """Compute beta1/beta2 directly from the full-map CSV for GUI display.

        This is a viewer fallback.  The strict post-processing routine can skip
        a geometry/mode when the guided-point filter leaves too few points for
        the configured Savitzky-Golay smoothing window.  In that situation the
        numerical-results viewer should still be able to plot an exploratory
        raw beta1/beta2 curve from the solved beta data.
        """
        df = sweep_data_to_dataframe(self.results)
        beta_col = f"beta_mode_{int(mode)}_rad_per_m"
        required = ["width_nm", "thickness_nm", "wavelength_um", "omega_rad_s", beta_col]
        missing = [c for c in required if c not in df.columns]
        if missing:
            return None, None, f"Cannot compute live {quantity}; missing columns: {missing}"

        g = df[(np.isclose(pd.to_numeric(df["width_nm"], errors="coerce"), width)) &
               (np.isclose(pd.to_numeric(df["thickness_nm"], errors="coerce"), thickness))].copy()
        if g.empty:
            return None, None, "No full-neff rows for this width/thickness."

        g = g.sort_values("omega_rad_s").reset_index(drop=True)
        finite = (
            np.isfinite(pd.to_numeric(g["omega_rad_s"], errors="coerce"))
            & np.isfinite(pd.to_numeric(g["wavelength_um"], errors="coerce"))
            & np.isfinite(pd.to_numeric(g[beta_col], errors="coerce"))
        )

        guided = guided_mask_for_mode(g, int(mode))
        if DISPERSION_VIEWER_SHOW_LEAKY_POINTS:
            valid = finite
            used_guided_filter = False
        else:
            valid = finite & guided
            # If the strict guided filter removes almost everything, fall back to
            # all finite points for GUI visualization instead of showing an empty plot.
            used_guided_filter = True
            if int(np.sum(valid)) < 3:
                valid = finite
                used_guided_filter = False

        g = g.loc[valid].copy().reset_index(drop=True)

        # Numerical differentiation requires strictly increasing unique omega values.
        # Duplicate geometry pairs in a run create repeated omega/wavelength rows;
        # np.gradient then divides by zero and the smoothing step crashes with NaN/inf.
        # Collapse duplicate omega samples by averaging beta and wavelength before
        # computing beta1/beta2. This also lets the viewer open old CSVs that already
        # contain duplicated geometry rows.
        g["_omega_num"] = pd.to_numeric(g["omega_rad_s"], errors="coerce")
        g["_beta_num"] = pd.to_numeric(g[beta_col], errors="coerce")
        g["_wavelength_nm_num"] = pd.to_numeric(g["wavelength_um"], errors="coerce") * 1000.0
        g = g[np.isfinite(g["_omega_num"]) & np.isfinite(g["_beta_num"]) & np.isfinite(g["_wavelength_nm_num"])]
        g = g.sort_values("_omega_num")
        g = (
            g.groupby("_omega_num", as_index=False)
             .agg(_beta_num=("_beta_num", "mean"), _wavelength_nm_num=("_wavelength_nm_num", "mean"))
             .sort_values("_omega_num")
             .reset_index(drop=True)
        )

        if len(g) < 3:
            return None, None, "Need at least 3 unique finite beta points to compute live beta1/beta2."

        omega = g["_omega_num"].to_numpy(dtype=float)
        beta = g["_beta_num"].to_numpy(dtype=float)
        wavelength_nm = g["_wavelength_nm_num"].to_numpy(dtype=float)

        # If enough points exist, use the same smoothing chain as the saved beta2 CSV.
        # Otherwise use a raw gradient fallback so short test sweeps still display.
        min_required = max(int(beta_smooth_window), int(beta1_smooth_window), int(beta2_smooth_window))
        try:
            if len(g) >= min_required:
                beta_for_beta1 = smooth_repeated(beta, beta_smooth_window, beta_poly_order, beta_smooth_passes)
                beta1 = np.gradient(beta_for_beta1, omega)
                if not np.all(np.isfinite(beta1)):
                    raise ValueError("non-finite beta1 after gradient")
                beta1_for_beta2 = smooth_repeated(beta1, beta1_smooth_window, beta1_poly_order, beta1_smooth_passes)
                beta2 = np.gradient(beta1_for_beta2, omega)
                beta2_plot = smooth_repeated(beta2 * 1e24, beta2_smooth_window, beta2_poly_order, beta2_smooth_passes)
                if not np.all(np.isfinite(beta2_plot)):
                    raise ValueError("non-finite beta2 after smoothing")
                treatment = "live smoothed"
            else:
                raise ValueError("not enough points for configured smoothing window")
        except Exception:
            edge_order = 2 if len(g) >= 3 else 1
            beta1 = np.gradient(beta, omega, edge_order=edge_order)
            beta2_plot = np.gradient(beta1, omega, edge_order=edge_order) * 1e24
            treatment = "live raw unique-omega"

        finite_y = np.isfinite(beta1) & np.isfinite(beta2_plot) & np.isfinite(wavelength_nm)
        wavelength_nm = wavelength_nm[finite_y]
        beta1 = beta1[finite_y]
        beta2_plot = beta2_plot[finite_y]
        if len(wavelength_nm) < 3:
            return None, None, "Live beta1/beta2 produced fewer than 3 finite unique points."

        y = beta1 if quantity == "beta1" else beta2_plot
        # Numerical differentiation is least reliable at the boundaries. For
        # beta2 especially, the first/last point can dominate an All-geometry
        # plot. Hide only the edge samples from the viewer; the underlying CSV
        # remains untouched.
        if quantity == "beta2" and len(y) > 6:
            wavelength_nm = wavelength_nm[1:-1]
            y = y[1:-1]
        ylabel = "β₁ [s/m]" if quantity == "beta1" else "β₂ [ps²/km]"
        if not used_guided_filter:
            ylabel += " (finite points; guided filter relaxed)"
        else:
            ylabel += f" ({treatment})"

        order = np.argsort(wavelength_nm)
        return wavelength_nm[order], y[order], ylabel

    def _beta2_results_curve(self, width, thickness, mode, quantity):
        # The beta2 CSV is intentionally guided-only by default.  For the
        # interactive viewer, optionally ignore that preprocessed guided-only
        # table and recompute beta1/beta2 live from all finite full-neff points,
        # so curves do not stop abruptly when a branch becomes leaky-like.
        if DISPERSION_VIEWER_SHOW_LEAKY_POINTS and quantity in {"beta1", "beta2"}:
            return self._live_beta1_beta2_curve_from_full_results(width, thickness, mode, quantity)
        df = sweep_data_to_dataframe(self.beta2_results)
        if df.empty:
            return self._live_beta1_beta2_curve_from_full_results(width, thickness, mode, quantity)
        if "width_nm" not in df.columns or "thickness_nm" not in df.columns:
            return self._live_beta1_beta2_curve_from_full_results(width, thickness, mode, quantity)
        df = df[(np.isclose(pd.to_numeric(df["width_nm"], errors="coerce"), width)) & (np.isclose(pd.to_numeric(df["thickness_nm"], errors="coerce"), thickness))]
        mode_col = next((c for c in ["mode_index_for_beta2", "mode_index", "mode"] if c in df.columns), None)
        if mode_col is not None:
            df = df[np.isclose(pd.to_numeric(df[mode_col], errors="coerce"), mode)]
        if df.empty:
            return self._live_beta1_beta2_curve_from_full_results(width, thickness, mode, quantity)
        x_col = "wavelength_um" if "wavelength_um" in df.columns else ("wavelength_nm" if "wavelength_nm" in df.columns else None)
        if x_col is None:
            return self._live_beta1_beta2_curve_from_full_results(width, thickness, mode, quantity)
        x = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=float)
        if x_col == "wavelength_um":
            x = x * 1000.0
        if quantity == "beta1":
            candidates = ["beta1_for_beta2_s_per_m", "beta1_smoothed_s_per_m", "beta1_raw_s_per_m", "beta1_raw_no_treatment_s_per_m"]
            ylabel = "β₁ [s/m]"
        else:
            candidates = ["beta2_plot_ps2_per_km", "beta2_smoothed_ps2_per_km", "beta2_raw_ps2_per_km", "beta2_raw_no_treatment_ps2_per_km", "beta2_s2_per_m"]
            ylabel = "β₂ [ps²/km]"
        y_col = next((c for c in candidates if c in df.columns), None)
        if y_col is None:
            return self._live_beta1_beta2_curve_from_full_results(width, thickness, mode, quantity)
        y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)
        if y_col == "beta2_s2_per_m":
            y = y * 1e24
        valid = np.isfinite(x) & np.isfinite(y)
        if not np.any(valid):
            return self._live_beta1_beta2_curve_from_full_results(width, thickness, mode, quantity)
        x = x[valid]
        y = y[valid]
        order = np.argsort(x)
        return x[order], y[order], ylabel

    def _clip_curve_to_x_axis_window(self, x, y):
        """Return only points inside the typed X-axis window, when one exists.

        This makes the axis boxes behave consistently for neff, beta, beta1,
        and beta2, including Width=All / Thickness=All plots.  Matplotlib xlim
        should already crop visually, but explicitly clipping before plotting
        avoids autoscale/legend/redraw side effects on some TkAgg/WSL setups.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.size == 0 or y.size == 0:
            return x, y
        xlo, _xstep, xhi = self._axis_min_step_max("x")
        if xlo is None or xhi is None:
            return x, y
        keep = np.isfinite(x) & np.isfinite(y) & (x >= min(xlo, xhi)) & (x <= max(xlo, xhi))
        if not np.any(keep):
            return x[:0], y[:0]
        return x[keep], y[keep]

    def _robust_autoscale_for_all_dispersion(self, plotted_y_values, quantity):
        """Use a percentile y-window for All beta1/beta2 when Y boxes are auto.

        Raw numerical differentiation can generate edge spikes, especially when
        beta1/beta2 is computed live from short test sweeps.  If the user has
        not typed a Y min/max, this keeps the All-geometry view readable while
        preserving manual Y-axis control when boxes are filled.
        """
        ylo, _ystep, yhi = self._axis_min_step_max("y")
        if ylo is not None and yhi is not None:
            return
        if quantity not in {"beta1", "beta2"}:
            return
        if len(plotted_y_values) == 0:
            return
        vals = np.concatenate([np.asarray(v, dtype=float).ravel() for v in plotted_y_values if len(v) > 0])
        vals = vals[np.isfinite(vals)]
        if vals.size < 5:
            return
        lo = float(np.nanpercentile(vals, 1.0))
        hi = float(np.nanpercentile(vals, 99.0))
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            pad = 0.06 * (hi - lo)
            self.ax_plot.set_ylim(lo - pad, hi + pad)

    def _selected_material_indices_for_plot(self):
        if getattr(self, "all_material_systems", False):
            return list(range(len(self.material_contexts)))
        return [int(self.isys)]

    def _material_box_text(self):
        return "All" if getattr(self, "all_material_systems", False) else self.label

    def _continuity_tracked_full_results_curve(self, width, thickness, mode, quantity):
        """Return a mode branch tracked by neff continuity across wavelength.

        The solver/CSV columns can swap near nearly-degenerate TE/TM branches,
        especially in square or weakly split geometries.  For the viewer, start
        from the requested mode at the first wavelength and then follow the
        closest neff at the next wavelength.  This does not change the saved CSV;
        it only makes the displayed neff/beta curve continuous.
        """
        df = self.results.copy()
        if df.empty or "width_nm" not in df.columns or "thickness_nm" not in df.columns or "wavelength_um" not in df.columns:
            return None
        df = df[(np.isclose(pd.to_numeric(df["width_nm"], errors="coerce"), width)) &
                (np.isclose(pd.to_numeric(df["thickness_nm"], errors="coerce"), thickness))].copy()
        if df.empty:
            return None
        neff_cols = sorted(
            [c for c in df.columns if re.match(r"^neff_mode_\d+$", str(c))],
            key=lambda c: int(re.search(r"(\d+)$", c).group(1))
        )
        if not neff_cols:
            return None
        mode = int(mode)
        start_col = f"neff_mode_{mode}"
        if start_col not in neff_cols:
            start_col = neff_cols[min(max(mode - 1, 0), len(neff_cols) - 1)]
        df["_wl_nm"] = pd.to_numeric(df["wavelength_um"], errors="coerce") * 1000.0
        df = df[np.isfinite(df["_wl_nm"])].sort_values("_wl_nm").reset_index(drop=True)
        if len(df) == 0:
            return None
        x_out, y_out = [], []
        prev_neff = None
        current_col = start_col
        for _, row in df.iterrows():
            vals = {c: pd.to_numeric(row.get(c), errors="coerce") for c in neff_cols}
            vals = {c: float(v) for c, v in vals.items() if np.isfinite(v)}
            if not vals:
                continue
            if prev_neff is None:
                chosen_col = current_col if current_col in vals else min(vals, key=lambda c: abs(int(re.search(r"(\d+)$", c).group(1)) - mode))
            else:
                chosen_col = min(vals, key=lambda c: abs(vals[c] - prev_neff))
            chosen_neff = vals[chosen_col]
            chosen_mode_num = int(re.search(r"(\d+)$", chosen_col).group(1))
            if quantity == "neff":
                y_val = chosen_neff
            else:
                beta_col = f"beta_mode_{chosen_mode_num}_rad_per_m"
                if beta_col in df.columns:
                    y_val = pd.to_numeric(row.get(beta_col), errors="coerce")
                else:
                    lam_m = float(row["_wl_nm"]) * 1e-9
                    y_val = 2.0 * np.pi * chosen_neff / lam_m if lam_m > 0 else np.nan
            if np.isfinite(y_val):
                x_out.append(float(row["_wl_nm"]))
                y_out.append(float(y_val))
                prev_neff = chosen_neff
                current_col = chosen_col
        if len(x_out) < 2:
            return None
        ylabel = "n_eff (continuity-tracked)" if quantity == "neff" else "β [rad/m] (continuity-tracked)"
        return np.asarray(x_out, dtype=float), np.asarray(y_out, dtype=float), ylabel

    def update_plot(self, _event):
        self._in_update_plot = True
        self._refresh_figure_titles()
        original_isys = int(self.isys)
        original_ctx = getattr(self, "current_material_context", None)
        original_results = getattr(self, "results", None)
        original_beta2_results = getattr(self, "beta2_results", None)
        original_label = getattr(self, "label", "")
        original_pairs = getattr(self, "geometry_pairs_tw", None)
        original_widths = getattr(self, "widths", None)
        original_thicknesses = getattr(self, "thicknesses", None)
        original_modes = getattr(self, "modes", None)
        try:
            self.ax_plot.clear()
            quantity = self.quantities[self.iq]
            ylabel = quantity
            plotted = 0
            plotted_y_values = []
            first_message = "No data for the selected curve."
            material_indices = self._selected_material_indices_for_plot()

            for material_index in material_indices:
                self.isys = int(material_index)
                self._load_current_material_context(reset_indices=False)
                selected_geometry_pairs = self._selected_geometry_pairs_for_plot()
                selected_modes = list(map(int, self.modes)) if self.all_modes else ([int(self.modes[self.im])] if len(self.modes) else [1])
                for thickness, width in selected_geometry_pairs:
                    for mode in selected_modes:
                        if quantity in ("neff", "beta"):
                            tracked = self._continuity_tracked_full_results_curve(width, thickness, mode, quantity)
                            if tracked is not None:
                                x, y, ylabel_or_message = tracked
                            else:
                                x, y, ylabel_or_message = self._full_results_curve(width, thickness, mode, quantity)
                        else:
                            x, y, ylabel_or_message = self._beta2_results_curve(width, thickness, mode, quantity)
                        if x is not None and y is not None and len(x) > 0:
                            x, y = self._clip_curve_to_x_axis_window(x, y)
                        if x is not None and y is not None and len(x) > 0:
                            prefix = f"{self.label}: " if len(material_indices) > 1 else ""
                            curve_label = f"{prefix}t={thickness:.0f} nm, w={width:.0f} nm, m{mode}"
                            self.ax_plot.plot(x, y, marker="o", linewidth=1.15, markersize=2.2, label=curve_label)
                            plotted_y_values.append(np.asarray(y, dtype=float))
                            ylabel = ylabel_or_message
                            plotted += 1
                        else:
                            first_message = ylabel_or_message

            # Restore the active single context for the control panel after plotting.
            self.isys = original_isys
            self.current_material_context = original_ctx
            self.results = original_results
            self.beta2_results = original_beta2_results
            self.label = original_label
            self.geometry_pairs_tw = original_pairs
            self.widths = original_widths
            self.thicknesses = original_thicknesses
            self.modes = original_modes

            if plotted == 0:
                first_pairs = list(getattr(self, "geometry_pairs_tw", []))
                if not first_pairs:
                    first_message = (
                        "No simulated geometry matches this Width/Thickness selection.\n"
                        "Use All for both Width and Thickness to show all explicit geometry pairs."
                    )
                self.ax_plot.text(0.5, 0.5, first_message, ha="center", va="center", transform=self.ax_plot.transAxes)

            self.ax_plot.set_ylabel(ylabel)
            self.ax_plot.set_xlabel("Wavelength [nm]")

            if plotted > 1:
                self.ax_plot.legend(fontsize=6.4, ncol=1, loc="best")

            width_text = "All" if self.all_widths else (f"{float(self.widths[self.iw]):.0f}" if len(self.widths) else "")
            thickness_text = "All" if self.all_thicknesses else (f"{float(self.thicknesses[self.it]):.0f}" if len(self.thicknesses) else "")
            mode_text = "All" if self.all_modes else (f"{int(self.modes[self.im])}" if len(self.modes) else "")
            material_title = "All material systems" if getattr(self, "all_material_systems", False) else self.label
            self.ax_plot.set_title(
                f"{material_title} | {quantity} vs wavelength | "
                f"t={thickness_text} nm | w={width_text} nm | mode {mode_text}",
                fontsize=11, weight="bold"
            )
            self.ax_plot.grid(True, alpha=0.3)
            self._robust_autoscale_for_all_dispersion(plotted_y_values, quantity)
            self._apply_axis_controls()

            self._set_textbox_value_safely(self.material_system_value_text, self._material_box_text())
            self._set_textbox_value_safely(self.width_value_text, width_text)
            self._set_textbox_value_safely(self.thickness_value_text, thickness_text)
            self._set_textbox_value_safely(self.mode_value_text, mode_text)
            self._set_textbox_value_safely(self.quantity_value_text, quantity)
            self._set_textbox_value_safely(self.x_min_value_text, self.x_min_text_value)
            self._set_textbox_value_safely(self.x_step_value_text, self.x_step_text_value)
            self._set_textbox_value_safely(self.x_max_value_text, self.x_max_text_value)
            self._set_textbox_value_safely(self.y_min_value_text, self.y_min_text_value)
            self._set_textbox_value_safely(self.y_step_value_text, self.y_step_text_value)
            self._set_textbox_value_safely(self.y_max_value_text, self.y_max_text_value)

            n_full = len(self.results) if self.results is not None else 0
            n_beta2 = len(self.beta2_results) if self.beta2_results is not None else 0
            summary = (
                f"Selection\n"
                f"---------\n"
                f"system   = {('All' if getattr(self, 'all_material_systems', False) else str(self.isys + 1) + '/' + str(len(self.material_contexts)) + ' ' + self.label)}\n"
                f"width    = {width_text} nm\n"
                f"thickness= {thickness_text} nm\n"
                f"mode     = {mode_text}\n"
                f"quantity = {quantity}\n"
                f"curves   = {plotted}\n\n"
                f"Axis boxes\n"
                f"----------\n"
                f"X min/step/max = {self.x_min_text_value or 'auto'} / {self.x_step_text_value or 'auto'} / {self.x_max_text_value or 'auto'}\n"
                f"Y min/step/max = {self.y_min_text_value or 'auto'} / {self.y_step_text_value or 'auto'} / {self.y_max_text_value or 'auto'}\n\n"
                f"Available data\n"
                f"--------------\n"
                f"full-neff rows = {n_full}\n"
                f"preprocessed beta2 rows = {n_beta2}\n"
                f"live beta1/beta2 fallback = {'yes' if n_beta2 == 0 else 'available if selected curve is missing'}\n"
                f"viewer leaky display = {'shown for beta1/beta2' if DISPERSION_VIEWER_SHOW_LEAKY_POINTS else 'hidden unless fallback needed'}\n"
                f"beta2 CSV analysis = {'guided-only' if BETA2_ANALYSIS_USE_GUIDED_POINTS_ONLY else 'all finite points'}\n"
                f"{self._geometry_availability_text()}\n\n"
                f"Controls\n"
                f"--------\n"
                f"Material accepts full name, index, or All.\n"
                f"Width/thickness/mode accept values or All.\n"
                f"neff/beta display uses continuity tracking.\n"
                f"Press Enter after typing.\n"
            )
            self.status_text.set_text(summary)
            self._refresh_figure_titles()
            self.fig.canvas.draw_idle()
        finally:
            self.isys = original_isys
            self.current_material_context = original_ctx
            self.results = original_results
            self.beta2_results = original_beta2_results
            self.label = original_label
            self.geometry_pairs_tw = original_pairs
            self.widths = original_widths
            self.thicknesses = original_thicknesses
            self.modes = original_modes
            self._in_update_plot = False

def open_end_of_sweep_gui(results_path, wl_core, n_core_table, wl_sio2, n_sio2, wl_top=None, n_top_table=None, beta2_results=None):
    results = load_csv(results_path)
    material_contexts = [{
        "label": f"{CORE_MATERIAL_NAME}-{SUBSTRATE_MATERIAL_NAME}-{TOP_CLADDING_MATERIAL_NAME}",
        "results_path": Path(results_path),
        "results": results,
        "results_df": sweep_data_to_dataframe(results),
        "beta2_results": sweep_data_to_dataframe(beta2_results),
        "core": CORE_MATERIAL_NAME,
        "substrate": SUBSTRATE_MATERIAL_NAME,
        "top": TOP_CLADDING_MATERIAL_NAME,
        "wl_core": wl_core,
        "n_core_table": n_core_table,
        "wl_sub": wl_sio2,
        "n_sub_table": n_sio2,
        "wl_top": wl_top if wl_top is not None else wl_sio2,
        "n_top_table": n_top_table if n_top_table is not None else n_sio2,
    }]
    SweepFieldViewer(results, wl_core, n_core_table, wl_sio2, n_sio2, wl_top=wl_top, n_top_table=n_top_table, material_contexts=material_contexts)
    SweepResultsCurveViewer(material_contexts)
    plt.show()

def open_material_system_batch_gui(material_contexts):
    if not material_contexts:
        return
    print("Opening end-of-sweep field viewer and numerical-results viewer for all material systems...")
    SweepFieldViewer(
        material_contexts[0]["results"],
        material_contexts[0]["wl_core"],
        material_contexts[0]["n_core_table"],
        material_contexts[0]["wl_sub"],
        material_contexts[0]["n_sub_table"],
        wl_top=material_contexts[0]["wl_top"],
        n_top_table=material_contexts[0]["n_top_table"],
        material_contexts=material_contexts,
    )
    SweepResultsCurveViewer(material_contexts)
    plt.show()


def frequency_thz_to_omega_rad_s(f_thz):
    return 2.0 * np.pi * float(f_thz) * 1e12


def wavelength_um_to_k0_rad_per_m(wavelength_um):
    wavelength_m = float(wavelength_um) * 1e-6
    return 2.0 * np.pi / wavelength_m


def neff_to_beta_rad_per_m(neff, wavelength_um):
    if not np.isfinite(neff):
        return np.nan
    k0 = wavelength_um_to_k0_rad_per_m(wavelength_um)
    return float(neff) * k0



def make_nan_mode(raw_mpb_band=np.nan):
    """Return one empty mode dictionary with the same keys as a solved mode."""
    return {
        "raw_mpb_band": raw_mpb_band,
        "neff": np.nan,
        "Aeff_um2": np.nan,
        "guidance_class": "unknown",
        "is_guided_by_neff": False,
        "neff_minus_clad": np.nan,
        "light_line_neff": np.nan,
        "mode_order_guess": "Unknown",
        "dominant_component_for_lobes": "Unknown",
        "lobe_count_total": np.nan,
        "lobe_count_x": np.nan,
        "lobe_count_y": np.nan,
        "lobe_orientation": "Unknown",
        "frac_ex": np.nan,
        "frac_ey": np.nan,
        "frac_ez": np.nan,
        "frac_ex_over_ey": np.nan,
        "angle_deg": np.nan,
    }


def mode_pol_score(mode, target):
    """
    Score a mode by how close it is to a desired physical branch.

    target="TE" favours Ex-dominated core energy.
    target="TM" favours Ey-dominated core energy.

    A small neff term is added only as a tie-breaker. This means the physical
    polarization identity dominates over tiny neff ordering changes near
    degeneracies, which is what causes glitches in square waveguides.
    """
    neff = mode.get("neff", np.nan)
    if not np.isfinite(neff):
        return -np.inf

    frac_ex = mode.get("frac_ex", np.nan)
    frac_ey = mode.get("frac_ey", np.nan)
    frac_ez = mode.get("frac_ez", np.nan)

    frac_ex = 0.0 if not np.isfinite(frac_ex) else float(frac_ex)
    frac_ey = 0.0 if not np.isfinite(frac_ey) else float(frac_ey)
    frac_ez = 0.0 if not np.isfinite(frac_ez) else float(frac_ez)

    if target.upper() == "TE":
        pol_score = frac_ex - frac_ey - 0.25 * frac_ez
    elif target.upper() == "TM":
        pol_score = frac_ey - frac_ex - 0.25 * frac_ez
    else:
        raise ValueError(f"Unsupported target polarization: {target}")

    return float(pol_score + 1e-6 * neff)


def reorder_modes_by_physical_identity(modes_out, num_modes=NUM_MODES):
    """
    Reorder MPB bands into user-facing mode numbers.

    If PHYSICAL_MODE_SORTING is False:
        mode_1 = highest neff, mode_2 = second-highest neff, ...

    If PHYSICAL_MODE_SORTING is True:
        mode_1 favours the Ex/TE-like branch, mode_2 favours the Ey/TM-like
        branch, and remaining modes are sorted by neff.  This reduces apparent
        neff glitches in square or near-square profiles where the first two
        bands can be nearly degenerate and swap eigenvalue order between
        wavelength points.
    """
    available = [dict(m) for m in modes_out]

    def neff_key(d):
        neff = d.get("neff", np.nan)
        return -np.inf if not np.isfinite(neff) else float(neff)

    if not PHYSICAL_MODE_SORTING:
        ordered = sorted(available, key=neff_key, reverse=True)
        while len(ordered) < num_modes:
            ordered.append(make_nan_mode())
        return ordered[:num_modes]

    ordered = []

    # First choose TE-like and TM-like candidates by polarization score.  This
    # is intentionally done before neff sorting because square waveguides can
    # make neff ordering unstable while the polarization branch is still the
    # branch the user wants to follow.
    for target in ("TE", "TM"):
        if not available or len(ordered) >= num_modes:
            break
        scores = [mode_pol_score(m, target) for m in available]
        best_idx = int(np.argmax(scores)) if scores else -1
        if best_idx >= 0 and np.isfinite(scores[best_idx]):
            ordered.append(available.pop(best_idx))

    # Remaining modes keep the simple neff order.
    available.sort(key=neff_key, reverse=True)
    ordered.extend(available)

    while len(ordered) < num_modes:
        ordered.append(make_nan_mode())

    return ordered[:num_modes]

def guess_mode_type_from_ex_ey_ratio(frac_ex, frac_ey, threshold=10.0):
    """
    Guess mode type from the |Ex|^2 / |Ey|^2 energy-fraction ratio.
    """
    if threshold <= 1.0:
        raise ValueError(f"threshold must be > 1. Got {threshold}")

    if (not np.isfinite(frac_ex)) or (not np.isfinite(frac_ey)):
        return "Unknown"

    tiny = 1e-30
    ratio = float(frac_ex) / max(float(frac_ey), tiny)

    if ratio >= threshold:
        return "TE"
    elif ratio <= 1.0 / threshold:
        return "TM"
    else:
        return "Hybrid"


def format_threshold_for_header(x):
    s = f"{float(x):g}"
    return s.replace(".", "p")


def safe_path_component(text, max_len=180):
    """Make a readable folder/file component safe for common filesystems."""
    text = str(text).strip()
    bad_chars = '<>:\"/\\|?*'
    for ch in bad_chars:
        text = text.replace(ch, '_')
    text = text.replace(' ', '_')
    while '__' in text:
        text = text.replace('__', '_')
    text = text.strip('._-')
    if not text:
        text = 'results'
    return text[:int(max_len)]


def build_run_output_folder(output_file_name):
    """Return the short family folder: rv<version>_<material-system>."""
    family = f"{run_source_label_for_filename()}_{stack_name_for_filename()}"
    prefix = str(RUN_FOLDER_PREFIX).strip()
    folder_name = safe_path_component("_".join([p for p in [prefix, family] if p]))

    if (
        RUN_MATERIAL_SYSTEM_SWEEP
        and _MATERIAL_SYSTEM_BATCH_ROOT_DIR is not None
        and _CURRENT_MATERIAL_SYSTEM_INDEX is not None
        and _CURRENT_MATERIAL_SYSTEM_TOTAL is not None
        and int(_CURRENT_MATERIAL_SYSTEM_TOTAL) > 1
    ):
        system_folder = material_system_subfolder_name(
            _CURRENT_MATERIAL_SYSTEM_INDEX,
            CORE_MATERIAL_NAME,
            SUBSTRATE_MATERIAL_NAME,
            TOP_CLADDING_MATERIAL_NAME,
        )
        return Path(_MATERIAL_SYSTEM_BATCH_ROOT_DIR) / system_folder / folder_name

    return Path.cwd() / folder_name



def run_single_material_system():
    global OUTPUT_FILE
    global core_model_source_label, core_model_source_kind, core_model_filename
    global substrate_model_source_label, substrate_model_source_kind, substrate_model_filename
    global top_model_source_label, top_model_source_kind, top_model_filename
    global wl_top_clad, n_top_clad
    global _CURRENT_MATERIAL_SYSTEM_INDEX, _CURRENT_MATERIAL_SYSTEM_TOTAL
    global _MATERIAL_SYSTEM_GUI_CONTEXTS

    sweep_validation()
    here = Path(__file__).resolve().parent

    wl_core, n_core_table, core_model_source_label, core_model_source_kind, core_model_filename = load_n_model_for_material(
        CORE_MATERIAL_NAME, explicit_file=CORE_N_MODEL_FILE, search_dir=here
    )
    wl_sio2, n_sio2, substrate_model_source_label, substrate_model_source_kind, substrate_model_filename = load_n_model_for_material(
        SUBSTRATE_MATERIAL_NAME, explicit_file=SUBSTRATE_N_MODEL_FILE, search_dir=here
    )
    wl_top_clad, n_top_clad, top_model_source_label, top_model_source_kind, top_model_filename = load_top_cladding_model(here)

    top_range_for_overlap = None if is_air_material(TOP_CLADDING_MATERIAL_NAME) else wl_top_clad

    manual_sweep_info = configure_active_spectral_sweep_from_manual_wavelength_request(
        wl_core, wl_sio2, top_range_for_overlap
    )

    auto_sweep_info = None
    if manual_sweep_info is None:
        auto_sweep_info = configure_active_spectral_sweep_from_material_limits(
            wl_core, wl_sio2, top_range_for_overlap
        )

    clip_info = restrict_active_spectral_sweep_to_material_range(
        wl_core, wl_sio2, top_range_for_overlap
    )

    OUTPUT_FILE = build_output_filename()

    if SAVE_EACH_RUN_IN_DEDICATED_FOLDER:
        run_output_dir = build_run_output_folder(OUTPUT_FILE)
    else:
        run_output_dir = Path.cwd()

    # Do not create the dedicated results folder yet.
    # It is created only after the user confirms the launch prompt below,
    # so cancelling the sweep does not leave behind an empty run folder.
    results_path = run_output_dir / OUTPUT_FILE

    print(
        "\nActive spectral sweep was clipped to the material-overlap range:\n"
        f"- {CORE_MATERIAL_NAME}: [{float(np.min(wl_core)):.6f}, {float(np.max(wl_core)):.6f}] um\n"
        f"- {SUBSTRATE_MATERIAL_NAME}: [{float(np.min(wl_sio2)):.6f}, {float(np.max(wl_sio2)):.6f}] um\n"
        + (
            f"- {TOP_CLADDING_MATERIAL_NAME}: [{float(np.min(wl_top_clad)):.6f}, {float(np.max(wl_top_clad)):.6f}] um\n"
            if not is_air_material(TOP_CLADDING_MATERIAL_NAME) else ""
        )
        + f"- Using sweep: [{clip_info['sweep_wl_min']:.6f}, {clip_info['sweep_wl_max']:.6f}] um "
        f"with {clip_info['n_points']} points\n"
    )

    print(f"Run output folder: {run_output_dir}")
    print(f"Results will be saved to: {results_path}")

    polar_flip_path = None
    if RUN_POLAR_FLIP_ANALYSIS:
        polar_flip_path = run_output_dir / build_neff_comparison_filename(
            mode_a=POLAR_FLIP_MODE_A,
            mode_b=POLAR_FLIP_MODE_B,
        )
        print(f"Polar-flip CSV will be saved to: {polar_flip_path}")
    else:
        print("Polar-flip CSV disabled by RUN_POLAR_FLIP_ANALYSIS = False")

    print_geometry_sweep_plan(results_path)

    geometries = build_geometry_list_nm()
    spectral = get_active_spectral_values()
    spectral_vals = spectral["values"]
    total_solves_current_system = len(geometries) * len(spectral_vals)
    total_solves_for_runtime = total_solves_current_system * (len(MATERIAL_SYSTEMS_TO_RUN) if RUN_MATERIAL_SYSTEM_SWEEP else 1)
    total_solves = total_solves_current_system

    print_summary_section("Polarization-flipping analysis", "=")
    if RUN_POLAR_FLIP_ANALYSIS:
        print("Status                  : ENABLED")
        print(f"Mode pair               : {POLAR_FLIP_MODE_A} vs {POLAR_FLIP_MODE_B}")
        print(f"CSV output              : {POLAR_FLIP_OUTPUT_TAG}.csv")
        print("Extra post-processing   : YES")
    else:
        print("Status                  : DISABLED")
        print("polar_flip CSV          : NOT GENERATED")

    print_summary_section("Dispersion / beta2 analysis", "=")
    if RUN_BETA2_POSTPROCESSING:
        print("Status                  : ENABLED")
        print(f"Modes for beta2         : {beta2_mode_indices_to_process() if RUN_BETA2_POSTPROCESSING else 'disabled'}")
        print("Beta2 CSV               : GENERATED")
        print("Octave-span CSV         : GENERATED")
        print(f"Structured plots         : {'YES' if MAKE_BETA2_PLOTS else 'NO'}")
        print(f"Field-profile folders    : {'YES' if SAVE_FIELD_PROFILES else 'NO'}")
    else:
        print("Status                  : DISABLED")
        print("beta2/octave CSVs       : NOT GENERATED")
        print("Structured plots         : NOT GENERATED")

    workload_solves_for_estimate = total_solves_for_runtime if (RUN_MATERIAL_SYSTEM_SWEEP and _CURRENT_MATERIAL_SYSTEM_INDEX in (None, 1)) else total_solves
    workload_mode_cases_for_estimate = workload_solves_for_estimate * NUM_MODES

    print_summary_section("Total MPB workload for this launch", "=")
    print(f"MPB solves               : {workload_solves_for_estimate}")
    print(f"Total mode cases         : {workload_mode_cases_for_estimate}")

    print_runtime_estimate(workload_solves_for_estimate)

    print_summary_section("Important runtime-estimate note", "=")
    print("Runtime calibration is currently MANUAL.")
    print("If the measured runtime differs significantly from this estimate,")
    print("please update ESTIMATE_SECONDS_PER_SOLVE_AT_RES24.\n")

    mesh_preview_fig, mesh_preview_geometries = (None, [])
    if not _MATERIAL_SYSTEM_BATCH_AUTORUN:
        mesh_preview_fig, mesh_preview_geometries = show_mesh_preview_before_confirmation()

    if _MATERIAL_SYSTEM_BATCH_AUTORUN:
        run_now = True
    else:
        run_now = ask_yes_no("Do you want to run this sweep now? [Y/N]: ")
    if not run_now:
        print("Sweep cancelled by user. No output folder was created.")
        return False

    # Create the output folder only after the user confirms the sweep.
    run_output_dir.mkdir(parents=True, exist_ok=True)

    # Save a portable GUI-only launcher immediately.  It can be run later from
    # this results folder to reopen the interactive viewers without rerunning
    # the wavelength sweep.
    try:
        write_results_gui_relauncher(run_output_dir)
    except Exception as exc:
        print(f"Warning: could not create GUI-only relauncher: {exc}")

    if mesh_preview_geometries:
        try:
            preview_path = save_mesh_preview_figure(run_output_dir, mesh_preview_geometries)
            if preview_path is not None:
                print(f"Saved mesh preview to: {preview_path}")
        except Exception as exc:
            print(f"Warning: could not save mesh preview figure: {exc}")

    print("\nStarting sweep...\n")

    spectral_tag = spectral["tag"]

    solve_counter = 0
    total_failures = 0
    start_time = time.time()

    initial_report = build_run_report_lines(
        status="running",
        start_time=start_time,
        total_solves=total_solves,
        solve_counter=solve_counter,
        total_failures=total_failures,
        extra={
            "run_output_folder": str(run_output_dir),
            "results_csv": results_path.name,
            "polar_flip_analysis_enabled": RUN_POLAR_FLIP_ANALYSIS,
            "polar_flip_csv": polar_flip_path.name if polar_flip_path is not None else "disabled",
            "polar_flip_mode_a": POLAR_FLIP_MODE_A,
            "polar_flip_mode_b": POLAR_FLIP_MODE_B,
            "dispersion_beta2_analysis_enabled": RUN_BETA2_POSTPROCESSING,
            "beta2_mode_index": BETA2_MODE_INDEX if RUN_BETA2_POSTPROCESSING else "disabled",
            "beta2_modes_processed": beta2_mode_indices_to_process() if RUN_BETA2_POSTPROCESSING else "disabled",
            "make_beta2_plots": MAKE_BETA2_PLOTS if RUN_BETA2_POSTPROCESSING else "disabled",
            "save_field_profiles": SAVE_FIELD_PROFILES,
            "bend_waveguide_enable": BEND_WAVEGUIDE_ENABLE,
            "bend_radius_um": BEND_RADIUS_UM if BEND_WAVEGUIDE_ENABLE else "disabled",
            "bend_conformal_model": BEND_CONFORMAL_MODEL if BEND_WAVEGUIDE_ENABLE else "disabled",
            "bend_radial_slices": BEND_RADIAL_SLICES if BEND_WAVEGUIDE_ENABLE else "disabled",
        },
    )

    if RUN_POLAR_FLIP_ANALYSIS:
        init_neff_polar_flip_csv(
            polar_flip_path,
            mode_a=POLAR_FLIP_MODE_A,
            mode_b=POLAR_FLIP_MODE_B,
            report_lines=initial_report,
        )

    with open(results_path, "w", newline="", encoding="utf-8") as f:
        write_report_header(f, initial_report)

        writer = csv.writer(f)

        header = [
            "width_nm",
            "thickness_nm",
            "frequency_THz",
            "wavelength_um",
            "omega_rad_s",
            "mpb_cell_SX_um",
            "mpb_cell_SY_um",
            "mpb_resolution_px_per_um",
            "mpb_grid_pitch_nm",
        ]

        if BEND_WAVEGUIDE_ENABLE and BEND_WRITE_RING_COLUMNS:
            header.extend([
                "bend_radius_um",
                "ring_circumference_um",
                "bend_conformal_model",
            ])

        thr_label = format_threshold_for_header(MODE_TYPE_RATIO_THRESHOLD)

        for mode_index in range(1, NUM_MODES + 1):
            header.extend([
                f"raw_mpb_band_mode_{mode_index}",
                f"neff_mode_{mode_index}",
                f"beta_mode_{mode_index}_rad_per_m",
                f"ring_azimuthal_mode_m_mode_{mode_index}" if BEND_WAVEGUIDE_ENABLE and BEND_WRITE_RING_COLUMNS else None,
                f"Aeff_um2_mode_{mode_index}",
                f"guidance_class_mode_{mode_index}",
                f"is_guided_by_neff_mode_{mode_index}",
                f"neff_minus_clad_mode_{mode_index}",
                f"light_line_neff_mode_{mode_index}",
                f"frac_ex_mode_{mode_index}",
                f"frac_ey_mode_{mode_index}",
                f"frac_ez_mode_{mode_index}",
                f"frac_ex_over_ey_mode_{mode_index}",
                f"angle_deg_mode_{mode_index}",
                f"mode_type_guess_ex_over_ey_thr_{thr_label}_mode_{mode_index}",
                f"mode_order_lobe_guess_mode_{mode_index}",
                f"dominant_component_for_lobes_mode_{mode_index}",
                f"lobe_count_total_mode_{mode_index}",
                f"lobe_count_x_mode_{mode_index}",
                f"lobe_count_y_mode_{mode_index}",
                f"lobe_orientation_mode_{mode_index}",
            ])

        header = [h for h in header if h is not None]
        writer.writerow(header)

        for w, t in geometries:
            width_um = w / 1000.0
            thickness_um = t / 1000.0
            sx_active, sy_active, res_active = set_active_cell_and_resolution_for_geometry(w, t)

            system_label_for_progress = f"{CORE_MATERIAL_NAME}-{SUBSTRATE_MATERIAL_NAME}-{TOP_CLADDING_MATERIAL_NAME}"
            print(f"\nSystem: {system_label_for_progress} | thickness={t:g} nm, width={w:g} nm | cell={sx_active:g}×{sy_active:g} µm | res={res_active:g} px/µm")

            geom_lambdas = []
            geom_freqs = []
            geom_neff_mode1 = []
            geom_neff_mode2 = []
            previous_modes_for_tracking = None

            for spectral_value in spectral_vals:
                if spectral_tag == "frq":
                    f_thz = spectral_value
                    wl = 299.792458 / f_thz
                elif spectral_tag == "wvl":
                    wl = spectral_value
                    f_thz = 299.792458 / wl
                else:
                    raise ValueError(f"Unsupported spectral tag: {spectral_tag}")

                omega_rad_s = frequency_thz_to_omega_rad_s(f_thz)

                try:
                    n_core = interp_checked(wl_core, n_core_table, wl, CORE_MATERIAL_NAME)
                    n_sub = interp_checked(wl_sio2, n_sio2, wl, SUBSTRATE_MATERIAL_NAME)
                    n_top = top_cladding_index_at_wavelength(wl)

                    modes_out = solve_modes_with_pol_metrics(
                        wl, n_core, n_sub, n_top, width_um, thickness_um,
                        previous_modes_for_tracking=previous_modes_for_tracking,
                    )
                    previous_modes_for_tracking = modes_out

                except Exception as exc:
                    total_failures += 1
                    print(
                        f"\n⚠️  Solve failed at "
                        f"w={w} nm, t={t} nm, wl={wl:.6f} um → {exc}"
                    )

                    previous_modes_for_tracking = None
                    modes_out = []
                    for _ in range(NUM_MODES):
                        modes_out.append({
                            "raw_mpb_band": np.nan,
                            "neff": np.nan,
                            "Aeff_um2": np.nan,
                            "guidance_class": "unknown",
                            "is_guided_by_neff": False,
                            "neff_minus_clad": np.nan,
                            "light_line_neff": np.nan,
                            "mode_order_guess": "Unknown",
                            "dominant_component_for_lobes": "Unknown",
                            "lobe_count_total": np.nan,
                            "lobe_count_x": np.nan,
                            "lobe_count_y": np.nan,
                            "lobe_orientation": "Unknown",
                            "frac_ex": np.nan,
                            "frac_ey": np.nan,
                            "frac_ez": np.nan,
                            "frac_ex_over_ey": np.nan,
                            "angle_deg": np.nan,
                        })

                row = [w, t, f_thz, wl, omega_rad_s, SX_UM, SY_UM, RESOLUTION, 1000.0 / float(RESOLUTION)]

                if BEND_WAVEGUIDE_ENABLE and BEND_WRITE_RING_COLUMNS:
                    row.extend([
                        float(BEND_RADIUS_UM),
                        float(2.0 * np.pi * float(BEND_RADIUS_UM)),
                        str(BEND_CONFORMAL_MODEL),
                    ])

                for m in modes_out:
                    beta_rad_per_m = neff_to_beta_rad_per_m(m["neff"], wl)

                    mode_type_guess = guess_mode_type_from_ex_ey_ratio(
                        frac_ex=m["frac_ex"],
                        frac_ey=m["frac_ey"],
                        threshold=MODE_TYPE_RATIO_THRESHOLD,
                    )

                    ring_azimuthal_m = np.nan
                    if BEND_WAVEGUIDE_ENABLE and BEND_WRITE_RING_COLUMNS and np.isfinite(beta_rad_per_m):
                        ring_azimuthal_m = float(beta_rad_per_m) * float(BEND_RADIUS_UM) * 1e-6

                    row.extend([
                        m.get("raw_mpb_band", np.nan),
                        m["neff"],
                        beta_rad_per_m,
                    ])
                    if BEND_WAVEGUIDE_ENABLE and BEND_WRITE_RING_COLUMNS:
                        row.append(ring_azimuthal_m)
                    row.extend([
                        m.get("Aeff_um2", np.nan),
                        m.get("guidance_class", "unknown"),
                        m.get("is_guided_by_neff", False),
                        m.get("neff_minus_clad", np.nan),
                        m.get("light_line_neff", np.nan),
                        m["frac_ex"],
                        m["frac_ey"],
                        m["frac_ez"],
                        m["frac_ex_over_ey"],
                        m["angle_deg"],
                        mode_type_guess,
                        m.get("mode_order_guess", "Unknown"),
                        m.get("dominant_component_for_lobes", "Unknown"),
                        m.get("lobe_count_total", np.nan),
                        m.get("lobe_count_x", np.nan),
                        m.get("lobe_count_y", np.nan),
                        m.get("lobe_orientation", "Unknown"),
                    ])

                writer.writerow(row)
                f.flush()
                os.fsync(f.fileno())

                geom_lambdas.append(wl)
                geom_freqs.append(f_thz)
                geom_neff_mode1.append(modes_out[0]["neff"] if len(modes_out) >= 1 else np.nan)
                geom_neff_mode2.append(modes_out[1]["neff"] if len(modes_out) >= 2 else np.nan)

                solve_counter += 1
                if solve_counter == 1 or solve_counter % 10 == 0 or solve_counter == total_solves:
                    print_progress_bar(solve_counter, total_solves, start_time)

            if RUN_POLAR_FLIP_ANALYSIS:
                polar_flip_row = build_neff_polar_flip_row_for_geometry(
                    width_nm=w,
                    thickness_nm=t,
                    lambdas=geom_lambdas,
                    freqs=geom_freqs,
                    neff_a=geom_neff_mode1,
                    neff_b=geom_neff_mode2,
                )
                append_neff_polar_flip_row(polar_flip_path, polar_flip_row)

    end_time = time.time()
    total_elapsed = end_time - start_time

    final_report = build_run_report_lines(
        status="completed",
        start_time=start_time,
        end_time=end_time,
        total_solves=total_solves,
        solve_counter=solve_counter,
        total_failures=total_failures,
        extra={
            "results_csv": results_path.name,
            "polar_flip_analysis_enabled": RUN_POLAR_FLIP_ANALYSIS,
            "polar_flip_csv": polar_flip_path.name if polar_flip_path is not None else "disabled",
            "polar_flip_mode_a": POLAR_FLIP_MODE_A,
            "polar_flip_mode_b": POLAR_FLIP_MODE_B,
            "dispersion_beta2_analysis_enabled": RUN_BETA2_POSTPROCESSING,
            "beta2_mode_index": BETA2_MODE_INDEX if RUN_BETA2_POSTPROCESSING else "disabled",
            "beta2_modes_processed": beta2_mode_indices_to_process() if RUN_BETA2_POSTPROCESSING else "disabled",
            "make_beta2_plots": MAKE_BETA2_PLOTS if RUN_BETA2_POSTPROCESSING else "disabled",
            "save_field_profiles": SAVE_FIELD_PROFILES,
        },
    )

    replace_report_header(results_path, final_report)
    if RUN_POLAR_FLIP_ANALYSIS:
        replace_report_header(polar_flip_path, final_report)

    if solve_counter > 0 and total_failures == 0:
        print(f"\nSweep completed successfully in {format_seconds(total_elapsed)}!")
    if RUN_POLAR_FLIP_ANALYSIS:
        print("Run report headers were written into the full-neff and polar-flip CSV files.")
        print(f"Polar-flip CSV saved to: {polar_flip_path}")
    else:
        print("Run report header was written into the full-map CSV file.")

    beta2_results_for_gui = None
    if RUN_BETA2_POSTPROCESSING:
        try:
            beta2_path, oct_path, beta2_plot_paths, oct_df = run_beta2_postprocessing_from_results(results_path)
            try:
                beta2_results_for_gui = load_beta2_csv_dataframe(beta2_path)
            except Exception as exc:
                print(f"Could not load beta2 CSV for numerical-results GUI: {exc}")
            if SAVE_FIELD_PROFILES:
                raw_df_for_profiles = pd.read_csv(results_path, comment="#")
                field_dir = plots_and_profiles_folder(results_path.parent)
                field_profile_paths = save_field_profiles_selected_points(
                    raw_df_for_profiles, wl_core, n_core_table, wl_sio2, n_sio2, field_dir
                )
                print(f"Field-profile images saved inside each width folder under: {FIELD_PROFILE_FOLDER_NAME}/")
                print(f"Field-profile selection mode: {FIELD_PROFILE_SELECTION_MODE}")
                print(f"Number of field-profile images: {len(field_profile_paths)}")
        except Exception as exc:
            print(f"Could not run integrated beta2/octave-span post-processing: {exc}")

    try:
        generated_files = [results_path]
        if polar_flip_path is not None:
            generated_files.append(polar_flip_path)
        if RUN_BETA2_POSTPROCESSING:
            generated_files.extend([locals().get("beta2_path"), locals().get("oct_path")])
        summary_path = write_simple_simulation_summary(
            run_output_dir, status="completed", extra_files=generated_files
        )
        print(f"Simulation summary saved to: {summary_path}")
    except Exception as exc:
        print(f"Warning: could not write simulation summary: {exc}")

    try:
        # Close any temporary Matplotlib figures from post-processing before opening the GUI.
        plt.close("all")
    except Exception:
        pass

    gui_context = {
        "label": f"{CORE_MATERIAL_NAME}-{SUBSTRATE_MATERIAL_NAME}-{TOP_CLADDING_MATERIAL_NAME}",
        "results_path": results_path,
        "results": load_csv(results_path),
        "results_df": load_sweep_csv_dataframe(results_path),
        "beta2_results": beta2_results_for_gui,
        "core": CORE_MATERIAL_NAME,
        "substrate": SUBSTRATE_MATERIAL_NAME,
        "top": TOP_CLADDING_MATERIAL_NAME,
        "wl_core": np.array(wl_core, dtype=float).copy(),
        "n_core_table": np.array(n_core_table, dtype=float).copy(),
        "wl_sub": np.array(wl_sio2, dtype=float).copy(),
        "n_sub_table": np.array(n_sio2, dtype=float).copy(),
        "wl_top": np.array(wl_top_clad, dtype=float).copy(),
        "n_top_table": np.array(n_top_clad, dtype=float).copy(),
    }

    if RUN_MATERIAL_SYSTEM_SWEEP and _CURRENT_MATERIAL_SYSTEM_TOTAL is not None and int(_CURRENT_MATERIAL_SYSTEM_TOTAL) > 1:
        _MATERIAL_SYSTEM_GUI_CONTEXTS.append(gui_context)
        print("End-of-sweep GUI postponed until all material systems finish.")
        return True

    print("Opening end-of-sweep field viewer...")

    try:
        open_end_of_sweep_gui(results_path, wl_core, n_core_table, wl_sio2, n_sio2, wl_top=wl_top_clad, n_top_table=n_top_clad, beta2_results=beta2_results_for_gui)
    except Exception as exc:
        print(f"Could not open end-of-sweep GUI: {exc}")
        print(f"Results were saved to: {results_path}")
        if RUN_POLAR_FLIP_ANALYSIS:
            print(f"Polar-flip CSV was saved to: {polar_flip_path}")

    return True


# ============================================================================
# Embedded fallback refractive-index n-model tables
# ============================================================================
# These tables are used only if the corresponding CSV file is not found next to
# the script. External CSV files still take priority, so you can override these
# models by placing a CSV with the same configured filename in the run folder.
#
# Material order: alphabetical by material name.

EMBEDDED_N_MODEL_CSV_BY_FILENAME = {
    # AlGaAs
    'n_AlGaAs_0p26-1p88_Papatryfonos2021.csv': 'wl,n\n0.26049,3.51372E+00\n0.26159,3.61822E+00\n0.26270,3.71793E+00\n0.26381,3.81057E+00\n0.26494,3.88712E+00\n0.26608,3.95268E+00\n0.26723,4.00723E+00\n0.26838,4.05007E+00\n0.26955,4.07990E+00\n0.27073,4.09828E+00\n0.27191,4.10742E+00\n0.27311,4.10872E+00\n0.27432,4.10364E+00\n0.27554,4.09408E+00\n0.27677,4.07850E+00\n0.27801,4.05987E+00\n0.27926,4.03886E+00\n0.28053,4.01653E+00\n0.28180,3.99416E+00\n0.28309,3.96957E+00\n0.28439,3.94618E+00\n0.28570,3.92289E+00\n0.28702,3.89985E+00\n0.28835,3.87721E+00\n0.28970,3.85556E+00\n0.29106,3.83502E+00\n0.29244,3.81541E+00\n0.29382,3.79696E+00\n0.29522,3.77983E+00\n0.29663,3.76393E+00\n0.29806,3.74872E+00\n0.29950,3.73505E+00\n0.30095,3.72216E+00\n0.30242,3.70964E+00\n0.30390,3.69868E+00\n0.30540,3.68860E+00\n0.30691,3.67973E+00\n0.30844,3.67177E+00\n0.30998,3.66449E+00\n0.31154,3.65804E+00\n0.31311,3.65303E+00\n0.31470,3.64882E+00\n0.31631,3.64571E+00\n0.31793,3.64371E+00\n0.31957,3.64262E+00\n0.32122,3.64259E+00\n0.32290,3.64369E+00\n0.32459,3.64591E+00\n0.32630,3.64919E+00\n0.32802,3.65367E+00\n0.32977,3.66006E+00\n0.33153,3.66741E+00\n0.33331,3.67592E+00\n0.33512,3.68602E+00\n0.33694,3.69809E+00\n0.33878,3.71158E+00\n0.34064,3.72808E+00\n0.34252,3.74713E+00\n0.34442,3.76936E+00\n0.34635,3.79481E+00\n0.34829,3.82553E+00\n0.35026,3.86155E+00\n0.35225,3.90417E+00\n0.35426,3.95316E+00\n0.35630,4.00775E+00\n0.35836,4.06826E+00\n0.36044,4.12843E+00\n0.36255,4.18606E+00\n0.36468,4.23930E+00\n0.36684,4.28689E+00\n0.36903,4.32958E+00\n0.37124,4.37022E+00\n0.37347,4.41304E+00\n0.37574,4.46069E+00\n0.37803,4.51529E+00\n0.38035,4.58010E+00\n0.38269,4.64949E+00\n0.38507,4.71232E+00\n0.38748,4.76047E+00\n0.38991,4.78839E+00\n0.39238,4.79421E+00\n0.39488,4.78245E+00\n0.39741,4.76060E+00\n0.39998,4.73192E+00\n0.40257,4.69900E+00\n0.40520,4.66328E+00\n0.40787,4.62638E+00\n0.41057,4.58943E+00\n0.41331,4.55309E+00\n0.41608,4.51785E+00\n0.41889,4.48339E+00\n0.42174,4.44958E+00\n0.42463,4.41712E+00\n0.42756,4.38563E+00\n0.43053,4.35489E+00\n0.43354,4.32536E+00\n0.43659,4.29715E+00\n0.43969,4.26976E+00\n0.44283,4.24305E+00\n0.44602,4.21710E+00\n0.44925,4.19207E+00\n0.45253,4.16774E+00\n0.45586,4.14447E+00\n0.45923,4.12196E+00\n0.46266,4.09997E+00\n0.46614,4.07881E+00\n0.46967,4.05883E+00\n0.47325,4.03927E+00\n0.47689,4.02044E+00\n0.48059,4.00215E+00\n0.48435,3.98430E+00\n0.48816,3.96661E+00\n0.49203,3.95010E+00\n0.49597,3.93411E+00\n0.49997,3.91862E+00\n0.50403,3.90370E+00\n0.50817,3.88926E+00\n0.51237,3.87585E+00\n0.51664,3.86310E+00\n0.52098,3.85100E+00\n0.52539,3.83936E+00\n0.52988,3.82698E+00\n0.53445,3.81301E+00\n0.53910,3.79825E+00\n0.54383,3.78303E+00\n0.54864,3.76777E+00\n0.55354,3.75358E+00\n0.55853,3.74003E+00\n0.56360,3.72694E+00\n0.56877,3.71433E+00\n0.57404,3.70237E+00\n0.57940,3.69148E+00\n0.58487,3.68147E+00\n0.59044,3.67218E+00\n0.59612,3.66381E+00\n0.60191,3.65913E+00\n0.60781,3.66213E+00\n0.61382,3.65827E+00\n0.61996,3.63519E+00\n0.62623,3.60707E+00\n0.63262,3.58299E+00\n0.63914,3.56372E+00\n0.64579,3.54636E+00\n0.65259,3.52940E+00\n0.65954,3.51299E+00\n0.66663,3.49737E+00\n0.67387,3.48304E+00\n0.68128,3.46957E+00\n0.68885,3.45716E+00\n0.69659,3.44615E+00\n0.70450,3.43482E+00\n0.71260,3.42473E+00\n0.72089,3.41438E+00\n0.72937,3.40418E+00\n0.73805,3.39480E+00\n0.74694,3.38754E+00\n0.75605,3.37932E+00\n0.76539,3.36973E+00\n0.77495,3.35902E+00\n0.78476,3.34746E+00\n0.79482,3.33746E+00\n0.80515,3.32778E+00\n0.81574,3.31922E+00\n0.82662,3.30924E+00\n0.83779,3.30375E+00\n0.84926,3.29667E+00\n0.86106,3.29123E+00\n0.87319,3.28616E+00\n0.88566,3.28004E+00\n0.89850,3.27420E+00\n0.91171,3.26806E+00\n0.92532,3.26199E+00\n0.93934,3.25597E+00\n0.95379,3.25165E+00\n0.96869,3.24758E+00\n0.98407,3.24399E+00\n0.99994,3.24050E+00\n1.01633,3.23693E+00\n1.03327,3.23201E+00\n1.05078,3.22694E+00\n1.06890,3.22198E+00\n1.08765,3.21709E+00\n1.10708,3.21239E+00\n1.12721,3.20777E+00\n1.14808,3.20327E+00\n1.16974,3.19890E+00\n1.19224,3.19460E+00\n1.21561,3.19043E+00\n1.23993,3.18625E+00\n1.26523,3.18225E+00\n1.29159,3.17836E+00\n1.31907,3.17447E+00\n1.34775,3.17077E+00\n1.37770,3.16710E+00\n1.40901,3.16348E+00\n1.44177,3.15996E+00\n1.47610,3.15650E+00\n1.51210,3.15316E+00\n1.54991,3.14984E+00\n1.58965,3.14661E+00\n1.63148,3.14347E+00\n1.67558,3.14040E+00\n1.72212,3.13741E+00\n1.77132,3.13441E+00\n1.82342,3.13149E+00\n1.87868,3.12917E+00\n\nwl,k\n0.26049,3.78850E+00\n0.26159,3.72601E+00\n0.26270,3.65284E+00\n0.26381,3.56877E+00\n0.26494,3.47405E+00\n0.26608,3.37424E+00\n0.26723,3.27193E+00\n0.26838,3.16899E+00\n0.26955,3.06694E+00\n0.27073,2.96799E+00\n0.27191,2.87345E+00\n0.27311,2.78389E+00\n0.27432,2.69976E+00\n0.27554,2.62102E+00\n0.27677,2.54874E+00\n0.27801,2.48336E+00\n0.27926,2.42341E+00\n0.28053,2.36895E+00\n0.28180,2.31962E+00\n0.28309,2.27527E+00\n0.28439,2.23505E+00\n0.28570,2.19874E+00\n0.28702,2.16580E+00\n0.28835,2.13576E+00\n0.28970,2.10918E+00\n0.29106,2.08543E+00\n0.29244,2.06383E+00\n0.29382,2.04443E+00\n0.29522,2.02700E+00\n0.29663,2.01135E+00\n0.29806,1.99800E+00\n0.29950,1.98575E+00\n0.30095,1.97469E+00\n0.30242,1.96500E+00\n0.30390,1.95670E+00\n0.30540,1.94982E+00\n0.30691,1.94385E+00\n0.30844,1.93853E+00\n0.30998,1.93384E+00\n0.31154,1.93035E+00\n0.31311,1.92820E+00\n0.31470,1.92658E+00\n0.31631,1.92573E+00\n0.31793,1.92574E+00\n0.31957,1.92645E+00\n0.32122,1.92795E+00\n0.32290,1.93016E+00\n0.32459,1.93304E+00\n0.32630,1.93663E+00\n0.32802,1.94088E+00\n0.32977,1.94618E+00\n0.33153,1.95228E+00\n0.33331,1.95918E+00\n0.33512,1.96680E+00\n0.33694,1.97497E+00\n0.33878,1.98442E+00\n0.34064,1.99469E+00\n0.34252,2.00593E+00\n0.34442,2.01800E+00\n0.34635,2.03080E+00\n0.34829,2.04430E+00\n0.35026,2.05733E+00\n0.35225,2.06845E+00\n0.35426,2.07597E+00\n0.35630,2.07808E+00\n0.35836,2.07076E+00\n0.36044,2.05254E+00\n0.36255,2.02594E+00\n0.36468,1.99348E+00\n0.36684,1.95774E+00\n0.36903,1.92156E+00\n0.37124,1.88785E+00\n0.37347,1.85649E+00\n0.37574,1.82593E+00\n0.37803,1.79305E+00\n0.38035,1.75035E+00\n0.38269,1.68546E+00\n0.38507,1.60165E+00\n0.38748,1.50250E+00\n0.38991,1.39322E+00\n0.39238,1.28441E+00\n0.39488,1.18568E+00\n0.39741,1.09638E+00\n0.39998,1.01599E+00\n0.40257,9.43970E-01\n0.40520,8.80380E-01\n0.40787,8.25220E-01\n0.41057,7.75150E-01\n0.41331,7.29810E-01\n0.41608,6.88970E-01\n0.41889,6.52620E-01\n0.42174,6.20450E-01\n0.42463,5.90150E-01\n0.42756,5.61470E-01\n0.43053,5.35090E-01\n0.43354,5.11080E-01\n0.43659,4.88770E-01\n0.43969,4.67800E-01\n0.44283,4.48300E-01\n0.44602,4.30160E-01\n0.44925,4.13010E-01\n0.45253,3.96820E-01\n0.45586,3.82650E-01\n0.45923,3.68560E-01\n0.46266,3.55320E-01\n0.46614,3.44780E-01\n0.46967,3.29940E-01\n0.47325,3.16010E-01\n0.47689,3.04490E-01\n0.48059,2.93970E-01\n0.48435,2.81950E-01\n0.48816,2.73620E-01\n0.49203,2.63910E-01\n0.49597,2.53800E-01\n0.49997,2.43950E-01\n0.50403,2.34840E-01\n0.50817,2.26200E-01\n0.51237,2.18170E-01\n0.51664,2.10780E-01\n0.52098,2.03290E-01\n0.52539,1.94880E-01\n0.52988,1.85540E-01\n0.53445,1.75390E-01\n0.53910,1.65550E-01\n0.54383,1.56510E-01\n0.54864,1.48480E-01\n0.55354,1.41390E-01\n0.55853,1.34250E-01\n0.56360,1.27250E-01\n0.56877,1.20520E-01\n0.57404,1.14030E-01\n0.57940,1.07320E-01\n0.58487,1.00680E-01\n0.59044,9.32700E-02\n0.59612,8.63500E-02\n0.60191,7.96200E-02\n0.60781,6.96300E-02\n0.61382,3.73900E-02\n0.61996,1.42600E-02\n0.62623,3.73000E-03\n0.63262,1.86000E-03\n0.63914,2.68000E-03\n0.64579,1.34000E-03\n0.65259,9.00000E-04\n0.65954,4.31000E-04\n0.66663,1.43000E-04\n0.67387,1.90000E-04\n0.68128,4.03000E-04\n0.68885,5.54000E-04\n0.69659,3.83000E-04\n0.70450,1.60000E-04\n0.71260,3.10000E-05\n0.72089,0.00000E+00\n0.72937,0.00000E+00\n0.73805,0.00000E+00\n0.74694,0.00000E+00\n0.75605,0.00000E+00\n0.76539,0.00000E+00\n0.77495,0.00000E+00\n0.78476,0.00000E+00\n0.79482,0.00000E+00\n0.80515,0.00000E+00\n0.81574,0.00000E+00\n0.82662,0.00000E+00\n0.83779,0.00000E+00\n0.84926,0.00000E+00\n0.86106,0.00000E+00\n0.87319,0.00000E+00\n0.88566,0.00000E+00\n0.89850,0.00000E+00\n0.91171,0.00000E+00\n0.92532,0.00000E+00\n0.93934,0.00000E+00\n0.95379,0.00000E+00\n0.96869,0.00000E+00\n0.98407,0.00000E+00\n0.99994,0.00000E+00\n1.01633,0.00000E+00\n1.03327,0.00000E+00\n1.05078,0.00000E+00\n1.06890,0.00000E+00\n1.08765,0.00000E+00\n1.10708,0.00000E+00\n1.12721,0.00000E+00\n1.14808,0.00000E+00\n1.16974,0.00000E+00\n1.19224,0.00000E+00\n1.21561,0.00000E+00\n1.23993,0.00000E+00\n1.26523,0.00000E+00\n1.29159,0.00000E+00\n1.31907,0.00000E+00\n1.34775,0.00000E+00\n1.37770,0.00000E+00\n1.40901,0.00000E+00\n1.44177,0.00000E+00\n1.47610,0.00000E+00\n1.51210,0.00000E+00\n1.54991,0.00000E+00\n1.58965,0.00000E+00\n1.63148,0.00000E+00\n1.67558,0.00000E+00\n1.72212,0.00000E+00\n1.77132,0.00000E+00\n1.82342,0.00000E+00\n1.87868,0.00000E+00\n',
    # GaP
    'n_GaP_0p235-1p7um_Khmelevskaia2021.csv': 'wl,n\n0.235,2.61161\n0.236,2.66529\n0.237,2.73213\n0.238,2.80956\n0.239,2.89493\n0.240,2.98561\n0.241,3.07902\n0.242,3.17246\n0.243,3.26313\n0.244,3.34986\n0.245,3.43243\n0.246,3.51076\n0.247,3.58488\n0.248,3.65487\n0.249,3.72083\n0.250,3.78292\n0.251,3.84123\n0.252,3.89574\n0.253,3.94638\n0.254,3.99305\n0.255,4.03560\n0.256,4.07385\n0.257,4.10749\n0.258,4.13607\n0.259,4.15936\n0.260,4.17757\n0.261,4.19101\n0.262,4.20008\n0.263,4.20525\n0.264,4.20708\n0.265,4.20624\n0.266,4.20361\n0.267,4.20010\n0.268,4.19615\n0.269,4.19197\n0.270,4.18774\n0.271,4.18355\n0.272,4.17946\n0.273,4.17550\n0.274,4.17165\n0.275,4.16787\n0.276,4.16409\n0.277,4.16032\n0.278,4.15660\n0.279,4.15298\n0.280,4.14951\n0.281,4.14624\n0.282,4.14325\n0.283,4.14061\n0.284,4.13839\n0.285,4.13671\n0.286,4.13561\n0.287,4.13515\n0.288,4.13534\n0.289,4.13618\n0.290,4.13768\n0.291,4.13985\n0.292,4.14266\n0.293,4.14611\n0.294,4.15017\n0.295,4.15479\n0.296,4.15996\n0.297,4.16567\n0.298,4.17194\n0.299,4.17882\n0.300,4.18632\n0.301,4.19450\n0.302,4.20341\n0.303,4.21310\n0.304,4.22365\n0.305,4.23514\n0.306,4.24771\n0.307,4.26144\n0.308,4.27636\n0.309,4.29245\n0.310,4.30970\n0.311,4.32807\n0.312,4.34754\n0.313,4.36805\n0.314,4.38959\n0.315,4.41212\n0.316,4.43562\n0.317,4.46010\n0.318,4.48560\n0.319,4.51210\n0.320,4.53948\n0.321,4.56759\n0.322,4.59625\n0.323,4.62528\n0.324,4.65445\n0.325,4.68355\n0.326,4.71233\n0.327,4.74052\n0.328,4.76782\n0.329,4.79388\n0.330,4.81825\n0.331,4.84033\n0.332,4.85978\n0.333,4.87648\n0.334,4.89035\n0.335,4.90136\n0.336,4.90954\n0.337,4.91492\n0.338,4.91755\n0.339,4.91751\n0.340,4.91489\n0.341,4.90980\n0.342,4.90237\n0.343,4.89278\n0.344,4.88122\n0.345,4.86800\n0.346,4.85329\n0.347,4.83724\n0.348,4.81998\n0.349,4.80159\n0.350,4.78220\n0.351,4.76190\n0.352,4.74079\n0.353,4.71898\n0.354,4.69657\n0.355,4.67369\n0.356,4.65045\n0.357,4.62699\n0.358,4.60350\n0.359,4.58017\n0.360,4.55730\n0.361,4.53509\n0.362,4.51365\n0.363,4.49310\n0.364,4.47349\n0.365,4.45488\n0.366,4.43729\n0.367,4.42075\n0.368,4.40525\n0.369,4.39077\n0.370,4.37730\n0.371,4.36477\n0.372,4.35314\n0.373,4.34232\n0.374,4.33222\n0.375,4.32269\n0.376,4.31355\n0.377,4.30459\n0.378,4.29569\n0.379,4.28679\n0.380,4.27783\n0.381,4.26875\n0.382,4.25954\n0.383,4.25016\n0.384,4.24061\n0.385,4.23088\n0.386,4.22096\n0.387,4.21087\n0.388,4.20062\n0.389,4.19023\n0.390,4.17972\n0.391,4.16913\n0.392,4.15851\n0.393,4.14791\n0.394,4.13742\n0.395,4.12715\n0.396,4.11714\n0.397,4.10743\n0.398,4.09804\n0.399,4.08901\n0.400,4.08034\n0.401,4.07203\n0.402,4.06410\n0.403,4.05655\n0.404,4.04937\n0.405,4.04256\n0.406,4.03610\n0.407,4.02999\n0.408,4.02421\n0.409,4.01874\n0.410,4.01356\n0.411,4.00863\n0.412,4.00393\n0.413,3.99942\n0.414,3.99503\n0.415,3.99071\n0.416,3.98643\n0.417,3.98216\n0.418,3.97788\n0.419,3.97357\n0.420,3.96923\n0.421,3.96483\n0.422,3.96037\n0.423,3.95584\n0.424,3.95124\n0.425,3.94656\n0.426,3.94180\n0.427,3.93696\n0.428,3.93203\n0.429,3.92703\n0.430,3.92194\n0.431,3.91677\n0.432,3.91153\n0.433,3.90622\n0.434,3.90085\n0.435,3.89543\n0.436,3.88997\n0.437,3.88450\n0.438,3.87901\n0.439,3.87351\n0.440,3.86802\n0.441,3.86253\n0.442,3.85705\n0.443,3.85158\n0.444,3.84613\n0.445,3.84069\n0.446,3.83528\n0.447,3.82989\n0.448,3.82452\n0.449,3.81918\n0.450,3.81387\n0.451,3.80859\n0.452,3.80334\n0.453,3.79812\n0.454,3.79293\n0.455,3.78778\n0.456,3.78266\n0.457,3.77758\n0.458,3.77254\n0.459,3.76753\n0.460,3.76256\n0.461,3.75763\n0.462,3.75274\n0.463,3.74789\n0.464,3.74309\n0.465,3.73832\n0.466,3.73359\n0.467,3.72890\n0.468,3.72426\n0.469,3.71966\n0.470,3.71510\n0.471,3.71058\n0.472,3.70611\n0.473,3.70168\n0.474,3.69729\n0.475,3.69294\n0.476,3.68864\n0.477,3.68438\n0.478,3.68016\n0.479,3.67599\n0.480,3.67186\n0.481,3.66777\n0.482,3.66372\n0.483,3.65972\n0.484,3.65576\n0.485,3.65185\n0.486,3.64797\n0.487,3.64415\n0.488,3.64036\n0.489,3.63662\n0.490,3.63292\n0.491,3.62927\n0.492,3.62565\n0.493,3.62209\n0.494,3.61856\n0.495,3.61508\n0.496,3.61164\n0.497,3.60824\n0.498,3.60488\n0.499,3.60156\n0.500,3.59828\n0.501,3.59504\n0.502,3.59184\n0.503,3.58868\n0.504,3.58555\n0.505,3.58246\n0.506,3.57941\n0.507,3.57640\n0.508,3.57341\n0.509,3.57046\n0.510,3.56755\n0.511,3.56466\n0.512,3.56181\n0.513,3.55898\n0.514,3.55619\n0.515,3.55342\n0.516,3.55068\n0.517,3.54796\n0.518,3.54526\n0.519,3.54258\n0.520,3.53993\n0.521,3.53728\n0.522,3.53466\n0.523,3.53204\n0.524,3.52945\n0.525,3.52686\n0.526,3.52429\n0.527,3.52173\n0.528,3.51918\n0.529,3.51664\n0.530,3.51411\n0.531,3.51159\n0.532,3.50908\n0.533,3.50659\n0.534,3.50410\n0.535,3.50162\n0.536,3.49915\n0.537,3.49669\n0.538,3.49425\n0.539,3.49181\n0.540,3.48938\n0.541,3.48696\n0.542,3.48455\n0.543,3.48215\n0.544,3.47976\n0.545,3.47739\n0.546,3.47502\n0.547,3.47267\n0.548,3.47033\n0.549,3.46800\n0.550,3.46569\n0.551,3.46339\n0.552,3.46110\n0.553,3.45884\n0.554,3.45659\n0.555,3.45436\n0.556,3.45215\n0.557,3.44997\n0.558,3.44780\n0.559,3.44566\n0.560,3.44354\n0.561,3.44145\n0.562,3.43937\n0.563,3.43732\n0.564,3.43529\n0.565,3.43329\n0.566,3.43130\n0.567,3.42935\n0.568,3.42741\n0.569,3.42550\n0.570,3.42360\n0.571,3.42174\n0.572,3.41989\n0.573,3.41807\n0.574,3.41626\n0.575,3.41448\n0.576,3.41272\n0.577,3.41098\n0.578,3.40926\n0.579,3.40756\n0.580,3.40588\n0.581,3.40422\n0.582,3.40258\n0.583,3.40095\n0.584,3.39935\n0.585,3.39775\n0.586,3.39618\n0.587,3.39462\n0.588,3.39308\n0.589,3.39155\n0.590,3.39003\n0.591,3.38853\n0.592,3.38703\n0.593,3.38555\n0.594,3.38408\n0.595,3.38261\n0.596,3.38115\n0.597,3.37969\n0.598,3.37824\n0.599,3.37679\n0.600,3.37535\n0.601,3.37390\n0.602,3.37247\n0.603,3.37103\n0.604,3.36960\n0.605,3.36816\n0.606,3.36673\n0.607,3.36530\n0.608,3.36388\n0.609,3.36245\n0.610,3.36102\n0.611,3.35960\n0.612,3.35817\n0.613,3.35674\n0.614,3.35532\n0.615,3.35390\n0.616,3.35247\n0.617,3.35105\n0.618,3.34962\n0.619,3.34820\n0.620,3.34677\n0.621,3.34535\n0.622,3.34393\n0.623,3.34251\n0.624,3.34108\n0.625,3.33966\n0.626,3.33824\n0.627,3.33682\n0.628,3.33541\n0.629,3.33399\n0.630,3.33257\n0.631,3.33116\n0.632,3.32975\n0.633,3.32834\n0.634,3.32693\n0.635,3.32553\n0.636,3.32413\n0.637,3.32273\n0.638,3.32134\n0.639,3.31995\n0.640,3.31857\n0.641,3.31719\n0.642,3.31582\n0.643,3.31446\n0.644,3.31310\n0.645,3.31176\n0.646,3.31042\n0.647,3.30908\n0.648,3.30776\n0.649,3.30644\n0.650,3.30514\n0.651,3.30384\n0.652,3.30255\n0.653,3.30127\n0.654,3.29999\n0.655,3.29873\n0.656,3.29747\n0.657,3.29623\n0.658,3.29499\n0.659,3.29377\n0.660,3.29255\n0.661,3.29134\n0.662,3.29014\n0.663,3.28895\n0.664,3.28777\n0.665,3.28660\n0.666,3.28544\n0.667,3.28429\n0.668,3.28315\n0.669,3.28201\n0.670,3.28089\n0.671,3.27977\n0.672,3.27867\n0.673,3.27757\n0.674,3.27648\n0.675,3.27541\n0.676,3.27434\n0.677,3.27328\n0.678,3.27222\n0.679,3.27118\n0.680,3.27015\n0.681,3.26912\n0.682,3.26811\n0.683,3.26710\n0.684,3.26610\n0.685,3.26511\n0.686,3.26412\n0.687,3.26315\n0.688,3.26218\n0.689,3.26122\n0.690,3.26027\n0.691,3.25933\n0.692,3.25839\n0.693,3.25746\n0.694,3.25654\n0.695,3.25562\n0.696,3.25471\n0.697,3.25381\n0.698,3.25291\n0.699,3.25203\n0.700,3.25114\n0.701,3.25026\n0.702,3.24939\n0.703,3.24853\n0.704,3.24767\n0.705,3.24682\n0.706,3.24597\n0.707,3.24512\n0.708,3.24429\n0.709,3.24346\n0.710,3.24263\n0.711,3.24181\n0.712,3.24099\n0.713,3.24018\n0.714,3.23938\n0.715,3.23858\n0.716,3.23778\n0.717,3.23699\n0.718,3.23621\n0.719,3.23543\n0.720,3.23465\n0.721,3.23388\n0.722,3.23311\n0.723,3.23235\n0.724,3.23159\n0.725,3.23084\n0.726,3.23009\n0.727,3.22935\n0.728,3.22861\n0.729,3.22787\n0.730,3.22714\n0.731,3.22642\n0.732,3.22569\n0.733,3.22498\n0.734,3.22426\n0.735,3.22355\n0.736,3.22285\n0.737,3.22214\n0.738,3.22145\n0.739,3.22075\n0.740,3.22006\n0.741,3.21938\n0.742,3.21869\n0.743,3.21801\n0.744,3.21734\n0.745,3.21667\n0.746,3.21600\n0.747,3.21534\n0.748,3.21468\n0.749,3.21402\n0.750,3.21337\n0.751,3.21272\n0.752,3.21207\n0.753,3.21143\n0.754,3.21079\n0.755,3.21016\n0.756,3.20952\n0.757,3.20889\n0.758,3.20827\n0.759,3.20765\n0.760,3.20703\n0.761,3.20641\n0.762,3.20580\n0.763,3.20519\n0.764,3.20458\n0.765,3.20398\n0.766,3.20338\n0.767,3.20279\n0.768,3.20219\n0.769,3.20160\n0.770,3.20101\n0.771,3.20043\n0.772,3.19985\n0.773,3.19927\n0.774,3.19869\n0.775,3.19812\n0.776,3.19755\n0.777,3.19698\n0.778,3.19642\n0.779,3.19586\n0.780,3.19530\n0.781,3.19474\n0.782,3.19419\n0.783,3.19364\n0.784,3.19309\n0.785,3.19255\n0.786,3.19201\n0.787,3.19147\n0.788,3.19093\n0.789,3.19040\n0.790,3.18987\n0.791,3.18934\n0.792,3.18881\n0.793,3.18829\n0.794,3.18776\n0.795,3.18725\n0.796,3.18673\n0.797,3.18622\n0.798,3.18570\n0.799,3.18520\n0.800,3.18469\n0.801,3.18418\n0.802,3.18368\n0.803,3.18318\n0.804,3.18269\n0.805,3.18219\n0.806,3.18170\n0.807,3.18121\n0.808,3.18072\n0.809,3.18024\n0.810,3.17975\n0.811,3.17927\n0.812,3.17879\n0.813,3.17832\n0.814,3.17784\n0.815,3.17737\n0.816,3.17690\n0.817,3.17643\n0.818,3.17597\n0.819,3.17550\n0.820,3.17504\n0.821,3.17458\n0.822,3.17413\n0.823,3.17367\n0.824,3.17322\n0.825,3.17277\n0.826,3.17232\n0.827,3.17187\n0.828,3.17143\n0.829,3.17098\n0.830,3.17054\n0.831,3.17010\n0.832,3.16967\n0.833,3.16923\n0.834,3.16880\n0.835,3.16837\n0.836,3.16794\n0.837,3.16751\n0.838,3.16708\n0.839,3.16666\n0.840,3.16624\n0.841,3.16582\n0.842,3.16540\n0.843,3.16498\n0.844,3.16457\n0.845,3.16416\n0.846,3.16375\n0.847,3.16334\n0.848,3.16293\n0.849,3.16252\n0.850,3.16212\n0.851,3.16172\n0.852,3.16132\n0.853,3.16092\n0.854,3.16052\n0.855,3.16013\n0.856,3.15973\n0.857,3.15934\n0.858,3.15895\n0.859,3.15856\n0.860,3.15817\n0.861,3.15779\n0.862,3.15740\n0.863,3.15702\n0.864,3.15664\n0.865,3.15626\n0.866,3.15589\n0.867,3.15551\n0.868,3.15513\n0.869,3.15476\n0.870,3.15439\n0.871,3.15402\n0.872,3.15365\n0.873,3.15329\n0.874,3.15292\n0.875,3.15256\n0.876,3.15220\n0.877,3.15184\n0.878,3.15148\n0.879,3.15112\n0.880,3.15076\n0.881,3.15041\n0.882,3.15005\n0.883,3.14970\n0.884,3.14935\n0.885,3.14900\n0.886,3.14866\n0.887,3.14831\n0.888,3.14796\n0.889,3.14762\n0.890,3.14728\n0.891,3.14694\n0.892,3.14660\n0.893,3.14626\n0.894,3.14592\n0.895,3.14559\n0.896,3.14525\n0.897,3.14492\n0.898,3.14459\n0.899,3.14426\n0.900,3.14393\n0.901,3.14360\n0.902,3.14328\n0.903,3.14295\n0.904,3.14263\n0.905,3.14231\n0.906,3.14199\n0.907,3.14167\n0.908,3.14135\n0.909,3.14103\n0.910,3.14071\n0.911,3.14040\n0.912,3.14009\n0.913,3.13977\n0.914,3.13946\n0.915,3.13915\n0.916,3.13884\n0.917,3.13854\n0.918,3.13823\n0.919,3.13792\n0.920,3.13762\n0.921,3.13732\n0.922,3.13702\n0.923,3.13671\n0.924,3.13642\n0.925,3.13612\n0.926,3.13582\n0.927,3.13552\n0.928,3.13523\n0.929,3.13493\n0.930,3.13464\n0.931,3.13435\n0.932,3.13406\n0.933,3.13377\n0.934,3.13348\n0.935,3.13319\n0.936,3.13291\n0.937,3.13262\n0.938,3.13234\n0.939,3.13206\n0.940,3.13177\n0.941,3.13149\n0.942,3.13121\n0.943,3.13093\n0.944,3.13066\n0.945,3.13038\n0.946,3.13010\n0.947,3.12983\n0.948,3.12955\n0.949,3.12928\n0.950,3.12901\n0.951,3.12874\n0.952,3.12847\n0.953,3.12820\n0.954,3.12793\n0.955,3.12767\n0.956,3.12740\n0.957,3.12713\n0.958,3.12687\n0.959,3.12661\n0.960,3.12634\n0.961,3.12608\n0.962,3.12582\n0.963,3.12556\n0.964,3.12531\n0.965,3.12505\n0.966,3.12479\n0.967,3.12454\n0.968,3.12428\n0.969,3.12403\n0.970,3.12377\n0.971,3.12352\n0.972,3.12327\n0.973,3.12302\n0.974,3.12277\n0.975,3.12252\n0.976,3.12228\n0.977,3.12203\n0.978,3.12178\n0.979,3.12154\n0.980,3.12129\n0.981,3.12105\n0.982,3.12081\n0.983,3.12057\n0.984,3.12033\n0.985,3.12009\n0.986,3.11985\n0.987,3.11961\n0.988,3.11937\n0.989,3.11913\n0.990,3.11890\n0.991,3.11866\n0.992,3.11843\n0.993,3.11820\n0.994,3.11796\n0.995,3.11773\n0.996,3.11750\n0.997,3.11727\n0.998,3.11704\n0.999,3.11681\n1.000,3.11659\n1.001,3.11636\n1.002,3.11613\n1.003,3.11591\n1.004,3.11568\n1.005,3.11546\n1.006,3.11523\n1.007,3.11501\n1.008,3.11479\n1.009,3.11457\n1.010,3.11435\n1.011,3.11413\n1.012,3.11391\n1.013,3.11369\n1.014,3.11348\n1.015,3.11326\n1.016,3.11304\n1.017,3.11283\n1.018,3.11261\n1.019,3.11240\n1.020,3.11219\n1.021,3.11198\n1.022,3.11176\n1.023,3.11155\n1.024,3.11134\n1.025,3.11113\n1.026,3.11092\n1.027,3.11072\n1.028,3.11051\n1.029,3.11030\n1.030,3.11010\n1.031,3.10989\n1.032,3.10969\n1.033,3.10948\n1.034,3.10928\n1.035,3.10908\n1.036,3.10887\n1.037,3.10867\n1.038,3.10847\n1.039,3.10827\n1.040,3.10807\n1.041,3.10787\n1.042,3.10768\n1.043,3.10748\n1.044,3.10728\n1.045,3.10709\n1.046,3.10689\n1.047,3.10670\n1.048,3.10650\n1.049,3.10631\n1.050,3.10611\n1.051,3.10592\n1.052,3.10573\n1.053,3.10554\n1.054,3.10535\n1.055,3.10516\n1.056,3.10497\n1.057,3.10478\n1.058,3.10459\n1.059,3.10440\n1.060,3.10422\n1.061,3.10403\n1.062,3.10385\n1.063,3.10366\n1.064,3.10348\n1.065,3.10329\n1.066,3.10311\n1.067,3.10292\n1.068,3.10274\n1.069,3.10256\n1.070,3.10238\n1.071,3.10220\n1.072,3.10202\n1.073,3.10184\n1.074,3.10166\n1.075,3.10148\n1.076,3.10130\n1.077,3.10113\n1.078,3.10095\n1.079,3.10077\n1.080,3.10060\n1.081,3.10042\n1.082,3.10025\n1.083,3.10007\n1.084,3.09990\n1.085,3.09973\n1.086,3.09956\n1.087,3.09938\n1.088,3.09921\n1.089,3.09904\n1.090,3.09887\n1.091,3.09870\n1.092,3.09853\n1.093,3.09836\n1.094,3.09819\n1.095,3.09803\n1.096,3.09786\n1.097,3.09769\n1.098,3.09753\n1.099,3.09736\n1.100,3.09720\n1.101,3.09703\n1.102,3.09687\n1.103,3.09670\n1.104,3.09654\n1.105,3.09638\n1.106,3.09622\n1.107,3.09605\n1.108,3.09589\n1.109,3.09573\n1.110,3.09557\n1.111,3.09541\n1.112,3.09525\n1.113,3.09509\n1.114,3.09493\n1.115,3.09478\n1.116,3.09462\n1.117,3.09446\n1.118,3.09431\n1.119,3.09415\n1.120,3.09399\n1.121,3.09384\n1.122,3.09368\n1.123,3.09353\n1.124,3.09338\n1.125,3.09322\n1.126,3.09307\n1.127,3.09292\n1.128,3.09276\n1.129,3.09261\n1.130,3.09246\n1.131,3.09231\n1.132,3.09216\n1.133,3.09201\n1.134,3.09186\n1.135,3.09171\n1.136,3.09156\n1.137,3.09142\n1.138,3.09127\n1.139,3.09112\n1.140,3.09098\n1.141,3.09083\n1.142,3.09068\n1.143,3.09054\n1.144,3.09039\n1.145,3.09025\n1.146,3.09010\n1.147,3.08996\n1.148,3.08982\n1.149,3.08967\n1.150,3.08953\n1.151,3.08939\n1.152,3.08925\n1.153,3.08911\n1.154,3.08896\n1.155,3.08882\n1.156,3.08868\n1.157,3.08854\n1.158,3.08840\n1.159,3.08827\n1.160,3.08813\n1.161,3.08799\n1.162,3.08785\n1.163,3.08771\n1.164,3.08758\n1.165,3.08744\n1.166,3.08730\n1.167,3.08717\n1.168,3.08703\n1.169,3.08690\n1.170,3.08676\n1.171,3.08663\n1.172,3.08649\n1.173,3.08636\n1.174,3.08623\n1.175,3.08609\n1.176,3.08596\n1.177,3.08583\n1.178,3.08570\n1.179,3.08557\n1.180,3.08543\n1.181,3.08530\n1.182,3.08517\n1.183,3.08504\n1.184,3.08491\n1.185,3.08479\n1.186,3.08466\n1.187,3.08453\n1.188,3.08440\n1.189,3.08427\n1.190,3.08414\n1.191,3.08402\n1.192,3.08389\n1.193,3.08376\n1.194,3.08364\n1.195,3.08351\n1.196,3.08339\n1.197,3.08326\n1.198,3.08314\n1.199,3.08301\n1.200,3.08289\n1.201,3.08276\n1.202,3.08264\n1.203,3.08252\n1.204,3.08240\n1.205,3.08227\n1.206,3.08215\n1.207,3.08203\n1.208,3.08191\n1.209,3.08179\n1.210,3.08167\n1.211,3.08155\n1.212,3.08143\n1.213,3.08131\n1.214,3.08119\n1.215,3.08107\n1.216,3.08095\n1.217,3.08083\n1.218,3.08071\n1.219,3.08059\n1.220,3.08048\n1.221,3.08036\n1.222,3.08024\n1.223,3.08013\n1.224,3.08001\n1.225,3.07989\n1.226,3.07978\n1.227,3.07966\n1.228,3.07955\n1.229,3.07943\n1.230,3.07932\n1.231,3.07920\n1.232,3.07909\n1.233,3.07898\n1.234,3.07886\n1.235,3.07875\n1.236,3.07864\n1.237,3.07853\n1.238,3.07841\n1.239,3.07830\n1.240,3.07819\n1.241,3.07808\n1.242,3.07797\n1.243,3.07786\n1.244,3.07775\n1.245,3.07764\n1.246,3.07753\n1.247,3.07742\n1.248,3.07731\n1.249,3.07720\n1.250,3.07709\n1.251,3.07698\n1.252,3.07688\n1.253,3.07677\n1.254,3.07666\n1.255,3.07655\n1.256,3.07645\n1.257,3.07634\n1.258,3.07623\n1.259,3.07613\n1.260,3.07602\n1.261,3.07592\n1.262,3.07581\n1.263,3.07571\n1.264,3.07560\n1.265,3.07550\n1.266,3.07539\n1.267,3.07529\n1.268,3.07518\n1.269,3.07508\n1.270,3.07498\n1.271,3.07488\n1.272,3.07477\n1.273,3.07467\n1.274,3.07457\n1.275,3.07447\n1.276,3.07436\n1.277,3.07426\n1.278,3.07416\n1.279,3.07406\n1.280,3.07396\n1.281,3.07386\n1.282,3.07376\n1.283,3.07366\n1.284,3.07356\n1.285,3.07346\n1.286,3.07336\n1.287,3.07326\n1.288,3.07317\n1.289,3.07307\n1.290,3.07297\n1.291,3.07287\n1.292,3.07277\n1.293,3.07268\n1.294,3.07258\n1.295,3.07248\n1.296,3.07239\n1.297,3.07229\n1.298,3.07219\n1.299,3.07210\n1.300,3.07200\n1.301,3.07191\n1.302,3.07181\n1.303,3.07172\n1.304,3.07162\n1.305,3.07153\n1.306,3.07143\n1.307,3.07134\n1.308,3.07124\n1.309,3.07115\n1.310,3.07106\n1.311,3.07096\n1.312,3.07087\n1.313,3.07078\n1.314,3.07069\n1.315,3.07059\n1.316,3.07050\n1.317,3.07041\n1.318,3.07032\n1.319,3.07023\n1.320,3.07014\n1.321,3.07005\n1.322,3.06996\n1.323,3.06987\n1.324,3.06977\n1.325,3.06968\n1.326,3.06960\n1.327,3.06951\n1.328,3.06942\n1.329,3.06933\n1.330,3.06924\n1.331,3.06915\n1.332,3.06906\n1.333,3.06897\n1.334,3.06888\n1.335,3.06880\n1.336,3.06871\n1.337,3.06862\n1.338,3.06853\n1.339,3.06845\n1.340,3.06836\n1.341,3.06827\n1.342,3.06819\n1.343,3.06810\n1.344,3.06802\n1.345,3.06793\n1.346,3.06784\n1.347,3.06776\n1.348,3.06767\n1.349,3.06759\n1.350,3.06751\n1.351,3.06743\n1.352,3.06736\n1.353,3.06728\n1.354,3.06720\n1.355,3.06712\n1.356,3.06705\n1.357,3.06697\n1.358,3.06689\n1.359,3.06681\n1.360,3.06673\n1.361,3.06666\n1.362,3.06658\n1.363,3.06650\n1.364,3.06642\n1.365,3.06635\n1.366,3.06627\n1.367,3.06619\n1.368,3.06611\n1.369,3.06604\n1.370,3.06596\n1.371,3.06588\n1.372,3.06580\n1.373,3.06573\n1.374,3.06565\n1.375,3.06557\n1.376,3.06549\n1.377,3.06541\n1.378,3.06534\n1.379,3.06526\n1.380,3.06518\n1.381,3.06510\n1.382,3.06503\n1.383,3.06495\n1.384,3.06487\n1.385,3.06479\n1.386,3.06472\n1.387,3.06464\n1.388,3.06456\n1.389,3.06448\n1.390,3.06440\n1.391,3.06433\n1.392,3.06425\n1.393,3.06417\n1.394,3.06409\n1.395,3.06402\n1.396,3.06394\n1.397,3.06386\n1.398,3.06378\n1.399,3.06371\n1.400,3.06363\n1.401,3.06355\n1.402,3.06347\n1.403,3.06339\n1.404,3.06332\n1.405,3.06324\n1.406,3.06316\n1.407,3.06308\n1.408,3.06301\n1.409,3.06293\n1.410,3.06285\n1.411,3.06277\n1.412,3.06270\n1.413,3.06262\n1.414,3.06254\n1.415,3.06246\n1.416,3.06238\n1.417,3.06231\n1.418,3.06223\n1.419,3.06215\n1.420,3.06207\n1.421,3.06200\n1.422,3.06192\n1.423,3.06184\n1.424,3.06176\n1.425,3.06169\n1.426,3.06161\n1.427,3.06154\n1.428,3.06147\n1.429,3.06140\n1.430,3.06133\n1.431,3.06125\n1.432,3.06118\n1.433,3.06111\n1.434,3.06104\n1.435,3.06097\n1.436,3.06091\n1.437,3.06084\n1.438,3.06077\n1.439,3.06070\n1.440,3.06063\n1.441,3.06056\n1.442,3.06049\n1.443,3.06042\n1.444,3.06035\n1.445,3.06029\n1.446,3.06022\n1.447,3.06015\n1.448,3.06008\n1.449,3.06001\n1.450,3.05995\n1.451,3.05988\n1.452,3.05981\n1.453,3.05975\n1.454,3.05968\n1.455,3.05961\n1.456,3.05955\n1.457,3.05948\n1.458,3.05941\n1.459,3.05935\n1.460,3.05928\n1.461,3.05921\n1.462,3.05915\n1.463,3.05908\n1.464,3.05902\n1.465,3.05895\n1.466,3.05889\n1.467,3.05882\n1.468,3.05876\n1.469,3.05869\n1.470,3.05863\n1.471,3.05856\n1.472,3.05850\n1.473,3.05844\n1.474,3.05837\n1.475,3.05831\n1.476,3.05824\n1.477,3.05818\n1.478,3.05812\n1.479,3.05805\n1.480,3.05799\n1.481,3.05793\n1.482,3.05786\n1.483,3.05780\n1.484,3.05774\n1.485,3.05768\n1.486,3.05761\n1.487,3.05755\n1.488,3.05749\n1.489,3.05743\n1.490,3.05736\n1.491,3.05730\n1.492,3.05724\n1.493,3.05718\n1.494,3.05712\n1.495,3.05706\n1.496,3.05700\n1.497,3.05694\n1.498,3.05687\n1.499,3.05681\n1.500,3.05675\n1.501,3.05669\n1.502,3.05663\n1.503,3.05657\n1.504,3.05651\n1.505,3.05645\n1.506,3.05639\n1.507,3.05633\n1.508,3.05627\n1.509,3.05621\n1.510,3.05615\n1.511,3.05609\n1.512,3.05604\n1.513,3.05598\n1.514,3.05592\n1.515,3.05586\n1.516,3.05580\n1.517,3.05574\n1.518,3.05568\n1.519,3.05563\n1.520,3.05557\n1.521,3.05551\n1.522,3.05545\n1.523,3.05539\n1.524,3.05534\n1.525,3.05528\n1.526,3.05522\n1.527,3.05516\n1.528,3.05511\n1.529,3.05505\n1.530,3.05499\n1.531,3.05494\n1.532,3.05488\n1.533,3.05482\n1.534,3.05477\n1.535,3.05471\n1.536,3.05465\n1.537,3.05460\n1.538,3.05454\n1.539,3.05449\n1.540,3.05443\n1.541,3.05437\n1.542,3.05432\n1.543,3.05426\n1.544,3.05421\n1.545,3.05415\n1.546,3.05410\n1.547,3.05404\n1.548,3.05399\n1.549,3.05393\n1.550,3.05388\n1.551,3.05382\n1.552,3.05377\n1.553,3.05371\n1.554,3.05366\n1.555,3.05361\n1.556,3.05355\n1.557,3.05350\n1.558,3.05345\n1.559,3.05339\n1.560,3.05334\n1.561,3.05328\n1.562,3.05323\n1.563,3.05318\n1.564,3.05312\n1.565,3.05307\n1.566,3.05302\n1.567,3.05297\n1.568,3.05291\n1.569,3.05286\n1.570,3.05281\n1.571,3.05276\n1.572,3.05270\n1.573,3.05265\n1.574,3.05260\n1.575,3.05255\n1.576,3.05250\n1.577,3.05244\n1.578,3.05239\n1.579,3.05234\n1.580,3.05229\n1.581,3.05224\n1.582,3.05219\n1.583,3.05214\n1.584,3.05208\n1.585,3.05203\n1.586,3.05198\n1.587,3.05193\n1.588,3.05188\n1.589,3.05183\n1.590,3.05178\n1.591,3.05173\n1.592,3.05168\n1.593,3.05163\n1.594,3.05158\n1.595,3.05153\n1.596,3.05148\n1.597,3.05143\n1.598,3.05138\n1.599,3.05133\n1.600,3.05128\n1.601,3.05123\n1.602,3.05118\n1.603,3.05113\n1.604,3.05108\n1.605,3.05104\n1.606,3.05099\n1.607,3.05094\n1.608,3.05089\n1.609,3.05084\n1.610,3.05079\n1.611,3.05074\n1.612,3.05070\n1.613,3.05065\n1.614,3.05060\n1.615,3.05055\n1.616,3.05050\n1.617,3.05046\n1.618,3.05041\n1.619,3.05036\n1.620,3.05031\n1.621,3.05027\n1.622,3.05022\n1.623,3.05017\n1.624,3.05012\n1.625,3.05008\n1.626,3.05003\n1.627,3.04998\n1.628,3.04994\n1.629,3.04989\n1.630,3.04984\n1.631,3.04980\n1.632,3.04975\n1.633,3.04970\n1.634,3.04966\n1.635,3.04961\n1.636,3.04956\n1.637,3.04952\n1.638,3.04947\n1.639,3.04943\n1.640,3.04938\n1.641,3.04933\n1.642,3.04929\n1.643,3.04924\n1.644,3.04920\n1.645,3.04915\n1.646,3.04911\n1.647,3.04906\n1.648,3.04902\n1.649,3.04897\n1.650,3.04893\n1.651,3.04888\n1.652,3.04884\n1.653,3.04879\n1.654,3.04875\n1.655,3.04870\n1.656,3.04866\n1.657,3.04862\n1.658,3.04857\n1.659,3.04853\n1.660,3.04848\n1.661,3.04844\n1.662,3.04840\n1.663,3.04835\n1.664,3.04831\n1.665,3.04826\n1.666,3.04822\n1.667,3.04818\n1.668,3.04813\n1.669,3.04809\n1.670,3.04805\n1.671,3.04800\n1.672,3.04796\n1.673,3.04792\n1.674,3.04787\n1.675,3.04783\n1.676,3.04779\n1.677,3.04775\n1.678,3.04770\n1.679,3.04766\n1.680,3.04762\n1.681,3.04758\n1.682,3.04753\n1.683,3.04749\n1.684,3.04745\n1.685,3.04741\n1.686,3.04737\n1.687,3.04732\n1.688,3.04728\n1.689,3.04724\n1.690,3.04720\n1.691,3.04716\n1.692,3.04712\n1.693,3.04707\n1.694,3.04703\n1.695,3.04699\n1.696,3.04695\n1.697,3.04691\n1.698,3.04687\n1.699,3.04683\n1.700,3.04679\n\nwl,k\n0.235,3.74054\n0.236,3.80122\n0.237,3.85485\n0.238,3.89896\n0.239,3.93207\n0.240,3.95337\n0.241,3.96258\n0.242,3.95989\n0.243,3.94671\n0.244,3.92536\n0.245,3.89742\n0.246,3.86401\n0.247,3.82601\n0.248,3.78413\n0.249,3.73892\n0.250,3.69080\n0.251,3.64003\n0.252,3.58682\n0.253,3.53139\n0.254,3.47396\n0.255,3.41475\n0.256,3.35397\n0.257,3.29191\n0.258,3.22903\n0.259,3.16625\n0.260,3.10439\n0.261,3.04413\n0.262,2.98604\n0.263,2.93066\n0.264,2.87841\n0.265,2.82969\n0.266,2.78469\n0.267,2.74311\n0.268,2.70445\n0.269,2.66834\n0.270,2.63447\n0.271,2.60258\n0.272,2.57245\n0.273,2.54389\n0.274,2.51672\n0.275,2.49083\n0.276,2.46617\n0.277,2.44277\n0.278,2.42060\n0.279,2.39966\n0.280,2.37992\n0.281,2.36137\n0.282,2.34397\n0.283,2.32770\n0.284,2.31252\n0.285,2.29836\n0.286,2.28513\n0.287,2.27272\n0.288,2.26105\n0.289,2.25003\n0.290,2.23959\n0.291,2.22967\n0.292,2.22020\n0.293,2.21112\n0.294,2.20239\n0.295,2.19397\n0.296,2.18588\n0.297,2.17812\n0.298,2.17071\n0.299,2.16364\n0.300,2.15691\n0.301,2.15051\n0.302,2.14442\n0.303,2.13862\n0.304,2.13310\n0.305,2.12780\n0.306,2.12266\n0.307,2.11752\n0.308,2.11222\n0.309,2.10661\n0.310,2.10058\n0.311,2.09401\n0.312,2.08681\n0.313,2.07887\n0.314,2.07012\n0.315,2.06046\n0.316,2.04983\n0.317,2.03813\n0.318,2.02523\n0.319,2.01088\n0.320,1.99487\n0.321,1.97702\n0.322,1.95718\n0.323,1.93520\n0.324,1.91098\n0.325,1.88440\n0.326,1.85538\n0.327,1.82385\n0.328,1.78974\n0.329,1.75301\n0.330,1.71366\n0.331,1.67192\n0.332,1.62829\n0.333,1.58321\n0.334,1.53703\n0.335,1.49011\n0.336,1.44275\n0.337,1.39524\n0.338,1.34783\n0.339,1.30079\n0.340,1.25433\n0.341,1.20870\n0.342,1.16410\n0.343,1.12075\n0.344,1.07883\n0.345,1.03843\n0.346,0.99955\n0.347,0.96218\n0.348,0.92635\n0.349,0.89208\n0.350,0.85938\n0.351,0.82829\n0.352,0.79883\n0.353,0.77105\n0.354,0.74497\n0.355,0.72064\n0.356,0.69809\n0.357,0.67735\n0.358,0.65847\n0.359,0.64148\n0.360,0.62629\n0.361,0.61275\n0.362,0.60067\n0.363,0.58989\n0.364,0.58025\n0.365,0.57158\n0.366,0.56374\n0.367,0.55657\n0.368,0.54994\n0.369,0.54369\n0.370,0.53768\n0.371,0.53180\n0.372,0.52590\n0.373,0.51986\n0.374,0.51357\n0.375,0.50691\n0.376,0.49980\n0.377,0.49230\n0.378,0.48448\n0.379,0.47641\n0.380,0.46816\n0.381,0.45980\n0.382,0.45138\n0.383,0.44296\n0.384,0.43459\n0.385,0.42634\n0.386,0.41824\n0.387,0.41035\n0.388,0.40273\n0.389,0.39541\n0.390,0.38843\n0.391,0.38186\n0.392,0.37572\n0.393,0.37005\n0.394,0.36488\n0.395,0.36018\n0.396,0.35590\n0.397,0.35198\n0.398,0.34839\n0.399,0.34509\n0.400,0.34202\n0.401,0.33915\n0.402,0.33644\n0.403,0.33385\n0.404,0.33135\n0.405,0.32889\n0.406,0.32644\n0.407,0.32397\n0.408,0.32144\n0.409,0.31882\n0.410,0.31608\n0.411,0.31320\n0.412,0.31013\n0.413,0.30686\n0.414,0.30336\n0.415,0.29967\n0.416,0.29578\n0.417,0.29174\n0.418,0.28755\n0.419,0.28323\n0.420,0.27880\n0.421,0.27429\n0.422,0.26969\n0.423,0.26504\n0.424,0.26034\n0.425,0.25561\n0.426,0.25086\n0.427,0.24611\n0.428,0.24138\n0.429,0.23666\n0.430,0.23199\n0.431,0.22736\n0.432,0.22280\n0.433,0.21831\n0.434,0.21390\n0.435,0.20959\n0.436,0.20539\n0.437,0.20128\n0.438,0.19727\n0.439,0.19336\n0.440,0.18955\n0.441,0.18582\n0.442,0.18219\n0.443,0.17864\n0.444,0.17518\n0.445,0.17180\n0.446,0.16851\n0.447,0.16529\n0.448,0.16215\n0.449,0.15909\n0.450,0.15611\n0.451,0.15320\n0.452,0.15036\n0.453,0.14759\n0.454,0.14489\n0.455,0.14226\n0.456,0.13969\n0.457,0.13719\n0.458,0.13475\n0.459,0.13237\n0.460,0.13005\n0.461,0.12779\n0.462,0.12559\n0.463,0.12344\n0.464,0.12135\n0.465,0.11931\n0.466,0.11732\n0.467,0.11538\n0.468,0.11349\n0.469,0.11165\n0.470,0.10986\n0.471,0.10811\n0.472,0.10641\n0.473,0.10475\n0.474,0.10314\n0.475,0.10156\n0.476,0.10003\n0.477,0.09853\n0.478,0.09707\n0.479,0.09565\n0.480,0.09427\n0.481,0.09292\n0.482,0.09160\n0.483,0.09032\n0.484,0.08907\n0.485,0.08785\n0.486,0.08666\n0.487,0.08550\n0.488,0.08436\n0.489,0.08326\n0.490,0.08218\n0.491,0.08112\n0.492,0.08009\n0.493,0.07908\n0.494,0.07809\n0.495,0.07711\n0.496,0.07616\n0.497,0.07523\n0.498,0.07431\n0.499,0.07340\n0.500,0.07251\n0.501,0.07163\n0.502,0.07076\n0.503,0.06991\n0.504,0.06906\n0.505,0.06822\n0.506,0.06739\n0.507,0.06657\n0.508,0.06575\n0.509,0.06494\n0.510,0.06413\n0.511,0.06333\n0.512,0.06253\n0.513,0.06173\n0.514,0.06093\n0.515,0.06013\n0.516,0.05933\n0.517,0.05852\n0.518,0.05772\n0.519,0.05691\n0.520,0.05611\n0.521,0.05530\n0.522,0.05449\n0.523,0.05369\n0.524,0.05288\n0.525,0.05208\n0.526,0.05128\n0.527,0.05049\n0.528,0.04970\n0.529,0.04892\n0.530,0.04815\n0.531,0.04738\n0.532,0.04662\n0.533,0.04586\n0.534,0.04512\n0.535,0.04439\n0.536,0.04366\n0.537,0.04295\n0.538,0.04225\n0.539,0.04155\n0.540,0.04088\n0.541,0.04021\n0.542,0.03956\n0.543,0.03892\n0.544,0.03830\n0.545,0.03769\n0.546,0.03710\n0.547,0.03652\n0.548,0.03596\n0.549,0.03541\n0.550,0.03489\n0.551,0.03438\n0.552,0.03389\n0.553,0.03341\n0.554,0.03296\n0.555,0.03252\n0.556,0.03210\n0.557,0.03169\n0.558,0.03129\n0.559,0.03091\n0.560,0.03055\n0.561,0.03019\n0.562,0.02985\n0.563,0.02951\n0.564,0.02918\n0.565,0.02887\n0.566,0.02856\n0.567,0.02825\n0.568,0.02796\n0.569,0.02766\n0.570,0.02738\n0.571,0.02710\n0.572,0.02682\n0.573,0.02654\n0.574,0.02626\n0.575,0.02599\n0.576,0.02572\n0.577,0.02545\n0.578,0.02517\n0.579,0.02490\n0.580,0.02462\n0.581,0.02434\n0.582,0.02406\n0.583,0.02378\n0.584,0.02349\n0.585,0.02320\n0.586,0.02290\n0.587,0.02260\n0.588,0.02229\n0.589,0.02197\n0.590,0.02165\n0.591,0.02132\n0.592,0.02098\n0.593,0.02064\n0.594,0.02028\n0.595,0.01992\n0.596,0.01955\n0.597,0.01918\n0.598,0.01880\n0.599,0.01841\n0.600,0.01802\n0.601,0.01762\n0.602,0.01723\n0.603,0.01682\n0.604,0.01642\n0.605,0.01601\n0.606,0.01561\n0.607,0.01520\n0.608,0.01479\n0.609,0.01438\n0.610,0.01397\n0.611,0.01356\n0.612,0.01315\n0.613,0.01274\n0.614,0.01234\n0.615,0.01194\n0.616,0.01154\n0.617,0.01114\n0.618,0.01075\n0.619,0.01036\n0.620,0.00997\n0.621,0.00959\n0.622,0.00922\n0.623,0.00885\n0.624,0.00848\n0.625,0.00813\n0.626,0.00777\n0.627,0.00743\n0.628,0.00709\n0.629,0.00676\n0.630,0.00644\n0.631,0.00612\n0.632,0.00581\n0.633,0.00552\n0.634,0.00523\n0.635,0.00495\n0.636,0.00467\n0.637,0.00441\n0.638,0.00416\n0.639,0.00392\n0.640,0.00369\n0.641,0.00347\n0.642,0.00326\n0.643,0.00305\n0.644,0.00286\n0.645,0.00268\n0.646,0.00250\n0.647,0.00233\n0.648,0.00217\n0.649,0.00202\n0.650,0.00188\n0.651,0.00174\n0.652,0.00161\n0.653,0.00149\n0.654,0.00137\n0.655,0.00126\n0.656,0.00116\n0.657,0.00106\n0.658,0.00097\n0.659,0.00089\n0.660,0.00081\n0.661,0.00073\n0.662,0.00066\n0.663,0.00060\n0.664,0.00054\n0.665,0.00048\n0.666,0.00043\n0.667,0.00038\n0.668,0.00033\n0.669,0.00029\n0.670,0.00026\n0.671,0.00022\n0.672,0.00019\n0.673,0.00017\n0.674,0.00014\n0.675,0.00012\n0.676,0.00010\n0.677,0.00008\n0.678,0.00007\n0.679,0.00005\n0.680,0.00004\n0.681,0.00003\n0.682,0.00003\n0.683,0.00002\n0.684,0.00001\n0.685,0.00001\n0.686,0.00001\n0.687,0\n0.688,0\n0.689,0\n0.690,0\n0.691,0\n0.692,0\n0.693,0\n0.694,0\n0.695,0\n0.696,0\n0.697,0\n0.698,0\n0.699,0\n0.700,0\n0.701,0\n0.702,0\n0.703,0\n0.704,0\n0.705,0\n0.706,0\n0.707,0\n0.708,0\n0.709,0\n0.710,0\n0.711,0\n0.712,0\n0.713,0\n0.714,0\n0.715,0\n0.716,0\n0.717,0\n0.718,0\n0.719,0\n0.720,0\n0.721,0\n0.722,0\n0.723,0\n0.724,0\n0.725,0\n0.726,0\n0.727,0\n0.728,0\n0.729,0\n0.730,0\n0.731,0\n0.732,0\n0.733,0\n0.734,0\n0.735,0\n0.736,0\n0.737,0\n0.738,0\n0.739,0\n0.740,0\n0.741,0\n0.742,0\n0.743,0\n0.744,0\n0.745,0\n0.746,0\n0.747,0\n0.748,0\n0.749,0\n0.750,0\n0.751,0\n0.752,0\n0.753,0\n0.754,0\n0.755,0\n0.756,0\n0.757,0\n0.758,0\n0.759,0\n0.760,0\n0.761,0\n0.762,0\n0.763,0\n0.764,0\n0.765,0\n0.766,0\n0.767,0\n0.768,0\n0.769,0\n0.770,0\n0.771,0\n0.772,0\n0.773,0\n0.774,0\n0.775,0\n0.776,0\n0.777,0\n0.778,0\n0.779,0\n0.780,0\n0.781,0\n0.782,0\n0.783,0\n0.784,0\n0.785,0\n0.786,0\n0.787,0\n0.788,0\n0.789,0\n0.790,0\n0.791,0\n0.792,0\n0.793,0\n0.794,0\n0.795,0\n0.796,0\n0.797,0\n0.798,0\n0.799,0\n0.800,0\n0.801,0\n0.802,0\n0.803,0\n0.804,0\n0.805,0\n0.806,0\n0.807,0\n0.808,0\n0.809,0\n0.810,0\n0.811,0\n0.812,0\n0.813,0\n0.814,0\n0.815,0\n0.816,0\n0.817,0\n0.818,0\n0.819,0\n0.820,0\n0.821,0\n0.822,0\n0.823,0\n0.824,0\n0.825,0\n0.826,0\n0.827,0\n0.828,0\n0.829,0\n0.830,0\n0.831,0\n0.832,0\n0.833,0\n0.834,0\n0.835,0\n0.836,0\n0.837,0\n0.838,0\n0.839,0\n0.840,0\n0.841,0\n0.842,0\n0.843,0\n0.844,0\n0.845,0\n0.846,0\n0.847,0\n0.848,0\n0.849,0\n0.850,0\n0.851,0\n0.852,0\n0.853,0\n0.854,0\n0.855,0\n0.856,0\n0.857,0\n0.858,0\n0.859,0\n0.860,0\n0.861,0\n0.862,0\n0.863,0\n0.864,0\n0.865,0\n0.866,0\n0.867,0\n0.868,0\n0.869,0\n0.870,0\n0.871,0\n0.872,0\n0.873,0\n0.874,0\n0.875,0\n0.876,0\n0.877,0\n0.878,0\n0.879,0\n0.880,0\n0.881,0\n0.882,0\n0.883,0\n0.884,0\n0.885,0\n0.886,0\n0.887,0\n0.888,0\n0.889,0\n0.890,0\n0.891,0\n0.892,0\n0.893,0\n0.894,0\n0.895,0\n0.896,0\n0.897,0\n0.898,0\n0.899,0\n0.900,0\n0.901,0\n0.902,0\n0.903,0\n0.904,0\n0.905,0\n0.906,0\n0.907,0\n0.908,0\n0.909,0\n0.910,0\n0.911,0\n0.912,0\n0.913,0\n0.914,0\n0.915,0\n0.916,0\n0.917,0\n0.918,0\n0.919,0\n0.920,0\n0.921,0\n0.922,0\n0.923,0\n0.924,0\n0.925,0\n0.926,0\n0.927,0\n0.928,0\n0.929,0\n0.930,0\n0.931,0\n0.932,0\n0.933,0\n0.934,0\n0.935,0\n0.936,0\n0.937,0\n0.938,0\n0.939,0\n0.940,0\n0.941,0\n0.942,0\n0.943,0\n0.944,0\n0.945,0\n0.946,0\n0.947,0\n0.948,0\n0.949,0\n0.950,0\n0.951,0\n0.952,0\n0.953,0\n0.954,0\n0.955,0\n0.956,0\n0.957,0\n0.958,0\n0.959,0\n0.960,0\n0.961,0\n0.962,0\n0.963,0\n0.964,0\n0.965,0\n0.966,0\n0.967,0\n0.968,0\n0.969,0\n0.970,0\n0.971,0\n0.972,0\n0.973,0\n0.974,0\n0.975,0\n0.976,0\n0.977,0\n0.978,0\n0.979,0\n0.980,0\n0.981,0\n0.982,0\n0.983,0\n0.984,0\n0.985,0\n0.986,0\n0.987,0\n0.988,0\n0.989,0\n0.990,0\n0.991,0\n0.992,0\n0.993,0\n0.994,0\n0.995,0\n0.996,0\n0.997,0\n0.998,0\n0.999,0\n1.000,0\n1.001,0\n1.002,0\n1.003,0\n1.004,0\n1.005,0\n1.006,0\n1.007,0\n1.008,0\n1.009,0\n1.010,0\n1.011,0\n1.012,0\n1.013,0\n1.014,0\n1.015,0\n1.016,0\n1.017,0\n1.018,0\n1.019,0\n1.020,0\n1.021,0\n1.022,0\n1.023,0\n1.024,0\n1.025,0\n1.026,0\n1.027,0\n1.028,0\n1.029,0\n1.030,0\n1.031,0\n1.032,0\n1.033,0\n1.034,0\n1.035,0\n1.036,0\n1.037,0\n1.038,0\n1.039,0\n1.040,0\n1.041,0\n1.042,0\n1.043,0\n1.044,0\n1.045,0\n1.046,0\n1.047,0\n1.048,0\n1.049,0\n1.050,0\n1.051,0\n1.052,0\n1.053,0\n1.054,0\n1.055,0\n1.056,0\n1.057,0\n1.058,0\n1.059,0\n1.060,0\n1.061,0\n1.062,0\n1.063,0\n1.064,0\n1.065,0\n1.066,0\n1.067,0\n1.068,0\n1.069,0\n1.070,0\n1.071,0\n1.072,0\n1.073,0\n1.074,0\n1.075,0\n1.076,0\n1.077,0\n1.078,0\n1.079,0\n1.080,0\n1.081,0\n1.082,0\n1.083,0\n1.084,0\n1.085,0\n1.086,0\n1.087,0\n1.088,0\n1.089,0\n1.090,0\n1.091,0\n1.092,0\n1.093,0\n1.094,0\n1.095,0\n1.096,0\n1.097,0\n1.098,0\n1.099,0\n1.100,0\n1.101,0\n1.102,0\n1.103,0\n1.104,0\n1.105,0\n1.106,0\n1.107,0\n1.108,0\n1.109,0\n1.110,0\n1.111,0\n1.112,0\n1.113,0\n1.114,0\n1.115,0\n1.116,0\n1.117,0\n1.118,0\n1.119,0\n1.120,0\n1.121,0\n1.122,0\n1.123,0\n1.124,0\n1.125,0\n1.126,0\n1.127,0\n1.128,0\n1.129,0\n1.130,0\n1.131,0\n1.132,0\n1.133,0\n1.134,0\n1.135,0\n1.136,0\n1.137,0\n1.138,0\n1.139,0\n1.140,0\n1.141,0\n1.142,0\n1.143,0\n1.144,0\n1.145,0\n1.146,0\n1.147,0\n1.148,0\n1.149,0\n1.150,0\n1.151,0\n1.152,0\n1.153,0\n1.154,0\n1.155,0\n1.156,0\n1.157,0\n1.158,0\n1.159,0\n1.160,0\n1.161,0\n1.162,0\n1.163,0\n1.164,0\n1.165,0\n1.166,0\n1.167,0\n1.168,0\n1.169,0\n1.170,0\n1.171,0\n1.172,0\n1.173,0\n1.174,0\n1.175,0\n1.176,0\n1.177,0\n1.178,0\n1.179,0\n1.180,0\n1.181,0\n1.182,0\n1.183,0\n1.184,0\n1.185,0\n1.186,0\n1.187,0\n1.188,0\n1.189,0\n1.190,0\n1.191,0\n1.192,0\n1.193,0\n1.194,0\n1.195,0\n1.196,0\n1.197,0\n1.198,0\n1.199,0\n1.200,0\n1.201,0\n1.202,0\n1.203,0\n1.204,0\n1.205,0\n1.206,0\n1.207,0\n1.208,0\n1.209,0\n1.210,0\n1.211,0\n1.212,0\n1.213,0\n1.214,0\n1.215,0\n1.216,0\n1.217,0\n1.218,0\n1.219,0\n1.220,0\n1.221,0\n1.222,0\n1.223,0\n1.224,0\n1.225,0\n1.226,0\n1.227,0\n1.228,0\n1.229,0\n1.230,0\n1.231,0\n1.232,0\n1.233,0\n1.234,0\n1.235,0\n1.236,0\n1.237,0\n1.238,0\n1.239,0\n1.240,0\n1.241,0\n1.242,0\n1.243,0\n1.244,0\n1.245,0\n1.246,0\n1.247,0\n1.248,0\n1.249,0\n1.250,0\n1.251,0\n1.252,0\n1.253,0\n1.254,0\n1.255,0\n1.256,0\n1.257,0\n1.258,0\n1.259,0\n1.260,0\n1.261,0\n1.262,0\n1.263,0\n1.264,0\n1.265,0\n1.266,0\n1.267,0\n1.268,0\n1.269,0\n1.270,0\n1.271,0\n1.272,0\n1.273,0\n1.274,0\n1.275,0\n1.276,0\n1.277,0\n1.278,0\n1.279,0\n1.280,0\n1.281,0\n1.282,0\n1.283,0\n1.284,0\n1.285,0\n1.286,0\n1.287,0\n1.288,0\n1.289,0\n1.290,0\n1.291,0\n1.292,0\n1.293,0\n1.294,0\n1.295,0\n1.296,0\n1.297,0\n1.298,0\n1.299,0\n1.300,0\n1.301,0\n1.302,0\n1.303,0\n1.304,0\n1.305,0\n1.306,0\n1.307,0\n1.308,0\n1.309,0\n1.310,0\n1.311,0\n1.312,0\n1.313,0\n1.314,0\n1.315,0\n1.316,0\n1.317,0\n1.318,0\n1.319,0\n1.320,0\n1.321,0\n1.322,0\n1.323,0\n1.324,0\n1.325,0\n1.326,0\n1.327,0\n1.328,0\n1.329,0\n1.330,0\n1.331,0\n1.332,0\n1.333,0\n1.334,0\n1.335,0\n1.336,0\n1.337,0\n1.338,0\n1.339,0\n1.340,0\n1.341,0\n1.342,0\n1.343,0\n1.344,0\n1.345,0\n1.346,0\n1.347,0\n1.348,0\n1.349,0\n1.350,0\n1.351,0\n1.352,0\n1.353,0\n1.354,0\n1.355,0\n1.356,0\n1.357,0\n1.358,0\n1.359,0\n1.360,0\n1.361,0\n1.362,0\n1.363,0\n1.364,0\n1.365,0\n1.366,0\n1.367,0\n1.368,0\n1.369,0\n1.370,0\n1.371,0\n1.372,0\n1.373,0\n1.374,0\n1.375,0\n1.376,0\n1.377,0\n1.378,0\n1.379,0\n1.380,0\n1.381,0\n1.382,0\n1.383,0\n1.384,0\n1.385,0\n1.386,0\n1.387,0\n1.388,0\n1.389,0\n1.390,0\n1.391,0\n1.392,0\n1.393,0\n1.394,0\n1.395,0\n1.396,0\n1.397,0\n1.398,0\n1.399,0\n1.400,0\n1.401,0\n1.402,0\n1.403,0\n1.404,0\n1.405,0\n1.406,0\n1.407,0\n1.408,0\n1.409,0\n1.410,0\n1.411,0\n1.412,0\n1.413,0\n1.414,0\n1.415,0\n1.416,0\n1.417,0\n1.418,0\n1.419,0\n1.420,0\n1.421,0\n1.422,0\n1.423,0\n1.424,0\n1.425,0\n1.426,0\n1.427,0\n1.428,0\n1.429,0\n1.430,0\n1.431,0\n1.432,0\n1.433,0\n1.434,0\n1.435,0\n1.436,0\n1.437,0\n1.438,0\n1.439,0\n1.440,0\n1.441,0\n1.442,0\n1.443,0\n1.444,0\n1.445,0\n1.446,0\n1.447,0\n1.448,0\n1.449,0\n1.450,0\n1.451,0\n1.452,0\n1.453,0\n1.454,0\n1.455,0\n1.456,0\n1.457,0\n1.458,0\n1.459,0\n1.460,0\n1.461,0\n1.462,0\n1.463,0\n1.464,0\n1.465,0\n1.466,0\n1.467,0\n1.468,0\n1.469,0\n1.470,0\n1.471,0\n1.472,0\n1.473,0\n1.474,0\n1.475,0\n1.476,0\n1.477,0\n1.478,0\n1.479,0\n1.480,0\n1.481,0\n1.482,0\n1.483,0\n1.484,0\n1.485,0\n1.486,0\n1.487,0\n1.488,0\n1.489,0\n1.490,0\n1.491,0\n1.492,0\n1.493,0\n1.494,0\n1.495,0\n1.496,0\n1.497,0\n1.498,0\n1.499,0\n1.500,0\n1.501,0\n1.502,0\n1.503,0\n1.504,0\n1.505,0\n1.506,0\n1.507,0\n1.508,0\n1.509,0\n1.510,0\n1.511,0\n1.512,0\n1.513,0\n1.514,0\n1.515,0\n1.516,0\n1.517,0\n1.518,0\n1.519,0\n1.520,0\n1.521,0\n1.522,0\n1.523,0\n1.524,0\n1.525,0\n1.526,0\n1.527,0\n1.528,0\n1.529,0\n1.530,0\n1.531,0\n1.532,0\n1.533,0\n1.534,0\n1.535,0\n1.536,0\n1.537,0\n1.538,0\n1.539,0\n1.540,0\n1.541,0\n1.542,0\n1.543,0\n1.544,0\n1.545,0\n1.546,0\n1.547,0\n1.548,0\n1.549,0\n1.550,0\n1.551,0\n1.552,0\n1.553,0\n1.554,0\n1.555,0\n1.556,0\n1.557,0\n1.558,0\n1.559,0\n1.560,0\n1.561,0\n1.562,0\n1.563,0\n1.564,0\n1.565,0\n1.566,0\n1.567,0\n1.568,0\n1.569,0\n1.570,0\n1.571,0\n1.572,0\n1.573,0\n1.574,0\n1.575,0\n1.576,0\n1.577,0\n1.578,0\n1.579,0\n1.580,0\n1.581,0\n1.582,0\n1.583,0\n1.584,0\n1.585,0\n1.586,0\n1.587,0\n1.588,0\n1.589,0\n1.590,0\n1.591,0\n1.592,0\n1.593,0\n1.594,0\n1.595,0\n1.596,0\n1.597,0\n1.598,0\n1.599,0\n1.600,0\n1.601,0\n1.602,0\n1.603,0\n1.604,0\n1.605,0\n1.606,0\n1.607,0\n1.608,0\n1.609,0\n1.610,0\n1.611,0\n1.612,0\n1.613,0\n1.614,0\n1.615,0\n1.616,0\n1.617,0\n1.618,0\n1.619,0\n1.620,0\n1.621,0\n1.622,0\n1.623,0\n1.624,0\n1.625,0\n1.626,0\n1.627,0\n1.628,0\n1.629,0\n1.630,0\n1.631,0\n1.632,0\n1.633,0\n1.634,0\n1.635,0\n1.636,0\n1.637,0\n1.638,0\n1.639,0\n1.640,0\n1.641,0\n1.642,0\n1.643,0\n1.644,0\n1.645,0\n1.646,0\n1.647,0\n1.648,0\n1.649,0\n1.650,0\n1.651,0\n1.652,0\n1.653,0\n1.654,0\n1.655,0\n1.656,0\n1.657,0\n1.658,0\n1.659,0\n1.660,0\n1.661,0\n1.662,0\n1.663,0\n1.664,0\n1.665,0\n1.666,0\n1.667,0\n1.668,0\n1.669,0\n1.670,0\n1.671,0\n1.672,0\n1.673,0\n1.674,0\n1.675,0\n1.676,0\n1.677,0\n1.678,0\n1.679,0\n1.680,0\n1.681,0\n1.682,0\n1.683,0\n1.684,0\n1.685,0\n1.686,0\n1.687,0\n1.688,0\n1.689,0\n1.690,0\n1.691,0\n1.692,0\n1.693,0\n1.694,0\n1.695,0\n1.696,0\n1.697,0\n1.698,0\n1.699,0\n1.700,0\n',
    # InGaP
    'n_InGaP_wvl0p7-24p8_Ferrini2002_EPI61_sellmeier.csv': 'wl,n\n0.700305017,3.433756848\n0.700714228,3.433023358\n0.701123918,3.432291427\n0.701534087,3.431561050\n0.701944736,3.430832222\n0.702355866,3.430104940\n0.702767478,3.429379198\n0.703179573,3.428654992\n0.703592151,3.427932318\n0.704005214,3.427211170\n0.704418763,3.426491544\n0.704832797,3.425773436\n0.705247318,3.425056842\n0.705662327,3.424341757\n0.706077825,3.423628176\n0.706493813,3.422916095\n0.706910291,3.422205509\n0.707327260,3.421496415\n0.707744721,3.420788808\n0.708162676,3.420082683\n0.708581124,3.419378037\n0.709000067,3.418674864\n0.709419506,3.417973161\n0.709839442,3.417272923\n0.710259875,3.416574146\n0.710680806,3.415876826\n0.711102236,3.415180959\n0.711524167,3.414486540\n0.711946598,3.413793565\n0.712369532,3.413102030\n0.712792968,3.412411931\n0.713216908,3.411723264\n0.713641353,3.411036024\n0.714066303,3.410350208\n0.714491759,3.409665811\n0.714917723,3.408982829\n0.715344195,3.408301258\n0.715771176,3.407621095\n0.716198667,3.406942335\n0.716626669,3.406264974\n0.717055183,3.405589008\n0.717484209,3.404914433\n0.717913750,3.404241245\n0.718343804,3.403569440\n0.718774375,3.402899015\n0.719205462,3.402229965\n0.719637066,3.401562286\n0.720069189,3.400895975\n0.720501831,3.400231028\n0.720934993,3.399567440\n0.721368676,3.398905209\n0.721802882,3.398244329\n0.722237610,3.397584798\n0.722672862,3.396926611\n0.723108640,3.396269765\n0.723544943,3.395614256\n0.723981773,3.394960081\n0.724419131,3.394307234\n0.724857017,3.393655714\n0.725295433,3.393005515\n0.725734380,3.392356635\n0.726173859,3.391709069\n0.726613870,3.391062814\n0.727054414,3.390417867\n0.727495494,3.389774223\n0.727937108,3.389131879\n0.728379259,3.388490832\n0.728821948,3.387851077\n0.729265175,3.387212612\n0.729708941,3.386575432\n0.730153248,3.385939534\n0.730598096,3.385304915\n0.731043487,3.384671571\n0.731489421,3.384039498\n0.731935899,3.383408694\n0.732382923,3.382779153\n0.732830493,3.382150874\n0.733278611,3.381523852\n0.733727276,3.380898085\n0.734176492,3.380273568\n0.734626257,3.379650298\n0.735076574,3.379028272\n0.735527444,3.378407487\n0.735978866,3.377787938\n0.736430844,3.377169623\n0.736883377,3.376552538\n0.737336466,3.375936681\n0.737790113,3.375322046\n0.738244318,3.374708633\n0.738699083,3.374096436\n0.739154408,3.373485452\n0.739610296,3.372875679\n0.740066746,3.372267113\n0.740523759,3.371659751\n0.740981338,3.371053590\n0.741439482,3.370448625\n0.741898193,3.369844855\n0.742357472,3.369242276\n0.742817320,3.368640884\n0.743277739,3.368040677\n0.743738728,3.367441652\n0.744200289,3.366843804\n0.744662424,3.366247131\n0.745125133,3.365651630\n0.745588418,3.365057298\n0.746052278,3.364464132\n0.746516717,3.363872127\n0.746981734,3.363281283\n0.747447330,3.362691594\n0.747913508,3.362103059\n0.748380267,3.361515674\n0.748847610,3.360929436\n0.749315536,3.360344342\n0.749784047,3.359760389\n0.750253145,3.359177574\n0.750722830,3.358595894\n0.751193104,3.358015346\n0.751663967,3.357435927\n0.752135420,3.356857634\n0.752607466,3.356280464\n0.753080104,3.355704414\n0.753553337,3.355129482\n0.754027164,3.354555663\n0.754501588,3.353982956\n0.754976609,3.353411357\n0.755452229,3.352840864\n0.755928448,3.352271474\n0.756405268,3.351703183\n0.756882690,3.351135989\n0.757360715,3.350569889\n0.757839345,3.350004880\n0.758318579,3.349440960\n0.758798420,3.348878125\n0.759278869,3.348316372\n0.759759926,3.347755700\n0.760241594,3.347196104\n0.760723873,3.346637583\n0.761206763,3.346080133\n0.761690268,3.345523753\n0.762174387,3.344968438\n0.762659121,3.344414186\n0.763144473,3.343860995\n0.763630443,3.343308861\n0.764117032,3.342757783\n0.764604242,3.342207756\n0.765092073,3.341658780\n0.765580527,3.341110850\n0.766069606,3.340563965\n0.766559309,3.340018121\n0.767049639,3.339473317\n0.767540597,3.338929548\n0.768032184,3.338386813\n0.768524400,3.337845109\n0.769017248,3.337304434\n0.769510729,3.336764784\n0.770004843,3.336226157\n0.770499593,3.335688551\n0.770994978,3.335151963\n0.771491001,3.334616390\n0.771987663,3.334081831\n0.772484964,3.333548281\n0.772982907,3.333015739\n0.773481491,3.332484202\n0.773980720,3.331953668\n0.774480593,3.331424134\n0.774981113,3.330895598\n0.775482280,3.330368057\n0.775984095,3.329841508\n0.776486560,3.329315950\n0.776989677,3.328791379\n0.777493446,3.328267793\n0.777997868,3.327745190\n0.778502945,3.327223567\n0.779008679,3.326702922\n0.779515070,3.326183252\n0.780022120,3.325664556\n0.780529830,3.325146829\n0.781038202,3.324630071\n0.781547236,3.324114279\n0.782056934,3.323599450\n0.782567297,3.323085581\n0.783078327,3.322572672\n0.783590024,3.322060718\n0.784102391,3.321549718\n0.784615428,3.321039670\n0.785129137,3.320530571\n0.785643520,3.320022418\n0.786158576,3.319515210\n0.786674309,3.319008944\n0.787190718,3.318503618\n0.787707806,3.317999229\n0.788225574,3.317495776\n0.788744023,3.316993255\n0.789263154,3.316491665\n0.789782969,3.315991004\n0.790303469,3.315491268\n0.790824656,3.314992456\n0.791346531,3.314494566\n0.791869095,3.313997595\n0.792392349,3.313501541\n0.792916296,3.313006402\n0.793440936,3.312512176\n0.793966270,3.312018860\n0.794492301,3.311526452\n0.795019029,3.311034951\n0.795546456,3.310544353\n0.796074583,3.310054656\n0.796603412,3.309565859\n0.797132944,3.309077960\n0.797663181,3.308590956\n0.798194123,3.308104844\n0.798725773,3.307619623\n0.799258131,3.307135291\n0.799791199,3.306651846\n0.800324979,3.306169285\n0.800859472,3.305687606\n0.801394680,3.305206808\n0.801930603,3.304726888\n0.802467243,3.304247843\n0.803004603,3.303769673\n0.803542682,3.303292374\n0.804081483,3.302815945\n0.804621007,3.302340384\n0.805161255,3.301865688\n0.805702230,3.301391856\n0.806243932,3.300918885\n0.806786362,3.300446774\n0.807329523,3.299975520\n0.807873416,3.299505122\n0.808418043,3.299035577\n0.808963404,3.298566883\n0.809509501,3.298099039\n0.810056337,3.297632042\n0.810603911,3.297165890\n0.811152226,3.296700582\n0.811701284,3.296236115\n0.812251085,3.295772488\n0.812801632,3.295309698\n0.813352926,3.294847743\n0.813904967,3.294386622\n0.814457759,3.293926333\n0.815011302,3.293466873\n0.815565599,3.293008241\n0.816120649,3.292550435\n0.816676456,3.292093452\n0.817233020,3.291637291\n0.817790343,3.291181951\n0.818348427,3.290727428\n0.818907273,3.290273722\n0.819466883,3.289820830\n0.820027259,3.289368750\n0.820588401,3.288917481\n0.821150312,3.288467021\n0.821712992,3.288017367\n0.822276445,3.287568518\n0.822840671,3.287120473\n0.823405671,3.286673228\n0.823971448,3.286226783\n0.824538003,3.285781136\n0.825105338,3.285336284\n0.825673454,3.284892226\n0.826242353,3.284448960\n0.826812036,3.284006484\n0.827382506,3.283564797\n0.827953763,3.283123897\n0.828525810,3.282683781\n0.829098647,3.282244448\n0.829672278,3.281805897\n0.830246702,3.281368125\n0.830821923,3.280931131\n0.831397941,3.280494912\n0.831974759,3.280059468\n0.832552377,3.279624797\n0.833130798,3.279190896\n0.833710023,3.278757763\n0.834290055,3.278325398\n0.834870894,3.277893799\n0.835452542,3.277462963\n0.836035001,3.277032889\n0.836618273,3.276603576\n0.837202359,3.276175021\n0.837787262,3.275747223\n0.838372982,3.275320180\n0.838959522,3.274893890\n0.839546883,3.274468353\n0.840135068,3.274043565\n0.840724077,3.273619526\n0.841313912,3.273196233\n0.841904576,3.272773686\n0.842496069,3.272351881\n0.843088395,3.271930819\n0.843681553,3.271510497\n0.844275547,3.271090913\n0.844870378,3.270672066\n0.845466048,3.270253954\n0.846062559,3.269836575\n0.846659911,3.269419929\n0.847258108,3.269004012\n0.847857151,3.268588825\n0.848457041,3.268174364\n0.849057781,3.267760629\n0.849659372,3.267347617\n0.850261816,3.266935328\n0.850865115,3.266523759\n0.851469271,3.266112910\n0.852074285,3.265702778\n0.852680160,3.265293362\n0.853286897,3.264884660\n0.853894499,3.264476670\n0.854502966,3.264069392\n0.855112300,3.263662824\n0.855722505,3.263256964\n0.856333581,3.262851810\n0.856945530,3.262447361\n0.857558355,3.262043616\n0.858172057,3.261640572\n0.858786637,3.261238229\n0.859402099,3.260836585\n0.860018444,3.260435638\n0.860635673,3.260035387\n0.861253788,3.259635830\n0.861872793,3.259236966\n0.862492687,3.258838793\n0.863113474,3.258441310\n0.863735156,3.258044515\n0.864357733,3.257648407\n0.864981209,3.257252985\n0.865605585,3.256858246\n0.866230862,3.256464190\n0.866857044,3.256070814\n0.867484132,3.255678118\n0.868112128,3.255286101\n0.868741033,3.254894759\n0.869370851,3.254504093\n0.870001582,3.254114100\n0.870633229,3.253724779\n0.871265794,3.253336130\n0.871899279,3.252948149\n0.872533686,3.252560837\n0.873169017,3.252174191\n0.873805273,3.251788210\n0.874442458,3.251402892\n0.875080572,3.251018237\n0.875719619,3.250634242\n0.876359599,3.250250907\n0.877000516,3.249868230\n0.877642371,3.249486210\n0.878285165,3.249104845\n0.878928903,3.248724134\n0.879573584,3.248344075\n0.880219212,3.247964667\n0.880865789,3.247585909\n0.881513316,3.247207799\n0.882161795,3.246830336\n0.882811230,3.246453519\n0.883461621,3.246077346\n0.884112972,3.245701816\n0.884765284,3.245326928\n0.885418559,3.244952679\n0.886072799,3.244579070\n0.886728007,3.244206098\n0.887384184,3.243833762\n0.888041334,3.243462061\n0.888699457,3.243090994\n0.889358557,3.242720559\n0.890018635,3.242350755\n0.890679694,3.241981580\n0.891341735,3.241613034\n0.892004761,3.241245114\n0.892668775,3.240877821\n0.893333777,3.240511151\n0.893999772,3.240145105\n0.894666760,3.239779681\n0.895334744,3.239414877\n0.896003726,3.239050692\n0.896673708,3.238687125\n0.897344694,3.238324175\n0.898016684,3.237961840\n0.898689682,3.237600120\n0.899363689,3.237239012\n0.900038707,3.236878516\n0.900714740,3.236518630\n0.901391789,3.236159354\n0.902069857,3.235800685\n0.902748946,3.235442623\n0.903429058,3.235085166\n0.904110195,3.234728313\n0.904792360,3.234372063\n0.905475556,3.234016415\n0.906159784,3.233661367\n0.906845046,3.233306919\n0.907531346,3.232953069\n0.908218686,3.232599815\n0.908907068,3.232247157\n0.909596494,3.231895093\n0.910286966,3.231543622\n0.910978488,3.231192744\n0.911671061,3.230842456\n0.912364688,3.230492758\n0.913059371,3.230143648\n0.913755113,3.229795125\n0.914451916,3.229447188\n0.915149782,3.229099836\n0.915848715,3.228753068\n0.916548716,3.228406882\n0.917249787,3.228061278\n0.917951932,3.227716254\n0.918655153,3.227371808\n0.919359452,3.227027941\n0.920064832,3.226684650\n0.920771296,3.226341934\n0.921478844,3.225999793\n0.922187482,3.225658226\n0.922897209,3.225317230\n0.923608031,3.224976805\n0.924319947,3.224636950\n0.925032963,3.224297664\n0.925747079,3.223958945\n0.926462299,3.223620792\n0.927178624,3.223283205\n0.927896058,3.222946182\n0.928614604,3.222609722\n0.929334263,3.222273824\n0.930055038,3.221938487\n0.930776932,3.221603710\n0.931499948,3.221269491\n0.932224088,3.220935829\n0.932949354,3.220602724\n0.933675750,3.220270175\n0.934403278,3.219938179\n0.935131941,3.219606737\n0.935861741,3.219275847\n0.936592681,3.218945507\n0.937324764,3.218615718\n0.938057992,3.218286477\n0.938792368,3.217957784\n0.939527895,3.217629638\n0.940264575,3.217302038\n0.941002412,3.216974982\n0.941741407,3.216648469\n0.942481564,3.216322499\n0.943222885,3.215997070\n0.943965374,3.215672182\n0.944709032,3.215347832\n0.945453863,3.215024021\n0.946199870,3.214700748\n0.946947054,3.214378010\n0.947695420,3.214055807\n0.948444969,3.213734139\n0.949195705,3.213413003\n0.949947630,3.213092400\n0.950700748,3.212772328\n0.951455061,3.212452785\n0.952210571,3.212133771\n0.952967283,3.211815286\n0.953725198,3.211497327\n0.954484319,3.211179894\n0.955244650,3.210862986\n0.956006194,3.210546602\n0.956768952,3.210230741\n0.957532929,3.209915402\n0.958298127,3.209600584\n0.959064548,3.209286285\n0.959832197,3.208972506\n0.960601075,3.208659244\n0.961371187,3.208346499\n0.962142534,3.208034271\n0.962915120,3.207722557\n0.963688947,3.207411357\n0.964464019,3.207100670\n0.965240339,3.206790496\n0.966017910,3.206480832\n0.966796735,3.206171679\n0.967576816,3.205863034\n0.968358158,3.205554898\n0.969140762,3.205247269\n0.969924632,3.204940147\n0.970709771,3.204633529\n0.971496183,3.204327416\n0.972283869,3.204021807\n0.973072834,3.203716700\n0.973863081,3.203412095\n0.974654612,3.203107990\n0.975447430,3.202804384\n0.976241540,3.202501278\n0.977036944,3.202198669\n0.977833645,3.201896558\n0.978631646,3.201594942\n0.979430951,3.201293821\n0.980231562,3.200993194\n0.981033483,3.200693061\n0.981836718,3.200393419\n0.982641269,3.200094270\n0.983447140,3.199795610\n0.984254333,3.199497440\n0.985062853,3.199199759\n0.985872702,3.198902565\n0.986683884,3.198605858\n0.987496401,3.198309638\n0.988310258,3.198013902\n0.989125458,3.197718650\n0.989942004,3.197423882\n0.990759899,3.197129596\n0.991579146,3.196835791\n0.992399749,3.196542467\n0.993221712,3.196249623\n0.994045038,3.195957257\n0.994869729,3.195665369\n0.995695791,3.195373959\n0.996523225,3.195083025\n0.997352035,3.194792566\n0.998182225,3.194502581\n0.999013799,3.194213070\n0.999846759,3.193924032\n1.000681109,3.193635466\n1.001516853,3.193347370\n1.002353994,3.193059745\n1.003192536,3.192772589\n1.004032482,3.192485902\n1.004873836,3.192199682\n1.005716601,3.191913929\n1.006560781,3.191628642\n1.007406379,3.191343820\n1.008253399,3.191059462\n1.009101844,3.190775568\n1.009951719,3.190492136\n1.010803027,3.190209166\n1.011655770,3.189926657\n1.012509954,3.189644608\n1.013365582,3.189363018\n1.014222657,3.189081887\n1.015081183,3.188801213\n1.015941163,3.188520996\n1.016802602,3.188241235\n1.017665503,3.187961929\n1.018529870,3.187683077\n1.019395707,3.187404679\n1.020263016,3.187126734\n1.021131803,3.186849241\n1.022002071,3.186572199\n1.022873823,3.186295607\n1.023747064,3.186019464\n1.024621797,3.185743771\n1.025498027,3.185468525\n1.026375756,3.185193726\n1.027254989,3.184919374\n1.028135729,3.184645467\n1.029017981,3.184372005\n1.029901749,3.184098987\n1.030787036,3.183826412\n1.031673846,3.183554280\n1.032562183,3.183282589\n1.033452052,3.183011339\n1.034343456,3.182740530\n1.035236398,3.182470159\n1.036130884,3.182200227\n1.037026917,3.181930733\n1.037924501,3.181661676\n1.038823640,3.181393055\n1.039724339,3.181124870\n1.040626600,3.180857119\n1.041530429,3.180589802\n1.042435829,3.180322919\n1.043342805,3.180056468\n1.044251360,3.179790448\n1.045161499,3.179524860\n1.046073226,3.179259702\n1.046986545,3.178994973\n1.047901460,3.178730673\n1.048817976,3.178466801\n1.049736096,3.178203357\n1.050655825,3.177940339\n1.051577167,3.177677746\n1.052500127,3.177415579\n1.053424708,3.177153836\n1.054350915,3.176892516\n1.055278752,3.176631620\n1.056208223,3.176371145\n1.057139333,3.176111092\n1.058072087,3.175851459\n1.059006487,3.175592247\n1.059942540,3.175333454\n1.060880249,3.175075079\n1.061819618,3.174817122\n1.062760653,3.174559582\n1.063703357,3.174302459\n1.064647734,3.174045751\n1.065593791,3.173789458\n1.066541530,3.173533579\n1.067490956,3.173278114\n1.068442074,3.173023062\n1.069394889,3.172768422\n1.070349404,3.172514194\n1.071305625,3.172260376\n1.072263556,3.172006968\n1.073223202,3.171753970\n1.074184567,3.171501380\n1.075147655,3.171249198\n1.076112473,3.170997424\n1.077079023,3.170746056\n1.078047312,3.170495094\n1.079017342,3.170244538\n1.079989121,3.169994386\n1.080962651,3.169744638\n1.081937937,3.169495293\n1.082914986,3.169246351\n1.083893800,3.168997810\n1.084874386,3.168749671\n1.085856747,3.168501932\n1.086840889,3.168254593\n1.087826817,3.168007654\n1.088814535,3.167761113\n1.089804048,3.167514970\n1.090795362,3.167269224\n1.091788480,3.167023874\n1.092783409,3.166778921\n1.093780152,3.166534362\n1.094778716,3.166290199\n1.095779104,3.166046429\n1.096781323,3.165803052\n1.097785376,3.165560068\n1.098791269,3.165317477\n1.099799008,3.165075276\n1.100808596,3.164833466\n1.101820040,3.164592046\n1.102833345,3.164351016\n1.103848514,3.164110375\n1.104865555,3.163870121\n1.105884471,3.163630255\n1.106905268,3.163390776\n1.107927952,3.163151683\n1.108952527,3.162912976\n1.109978999,3.162674654\n1.111007373,3.162436716\n1.112037654,3.162199162\n1.113069847,3.161961991\n1.114103959,3.161725202\n1.115139994,3.161488796\n1.116177958,3.161252770\n1.117217855,3.161017125\n1.118259693,3.160781861\n1.119303475,3.160546975\n1.120349207,3.160312469\n1.121396895,3.160078340\n1.122446545,3.159844589\n1.123498161,3.159611215\n1.124551750,3.159378218\n1.125607317,3.159145596\n1.126664867,3.158913349\n1.127724406,3.158681477\n1.128785940,3.158449979\n1.129849474,3.158218854\n1.130915014,3.157988101\n1.131982566,3.157757721\n1.133052136,3.157527713\n1.134123728,3.157298075\n1.135197349,3.157068808\n1.136273005,3.156839911\n1.137350702,3.156611382\n1.138430444,3.156383223\n1.139512239,3.156155431\n1.140596091,3.155928007\n1.141682007,3.155700949\n1.142769993,3.155474258\n1.143860055,3.155247933\n1.144952198,3.155021973\n1.146046429,3.154796377\n1.147142753,3.154571145\n1.148241177,3.154346276\n1.149341706,3.154121771\n1.150444347,3.153897627\n1.151549105,3.153673846\n1.152655988,3.153450425\n1.153765000,3.153227365\n1.154876148,3.153004665\n1.155989439,3.152782324\n1.157104878,3.152560342\n1.158222472,3.152338718\n1.159342227,3.152117453\n1.160464149,3.151896544\n1.161588245,3.151675992\n1.162714520,3.151455796\n1.163842982,3.151235955\n1.164973636,3.151016469\n1.166106489,3.150797338\n1.167241548,3.150578561\n1.168378818,3.150360137\n1.169518307,3.150142065\n1.170660020,3.149924346\n1.171803965,3.149706979\n1.172950147,3.149489962\n1.174098575,3.149273297\n1.175249253,3.149056981\n1.176402188,3.148841015\n1.177557389,3.148625398\n1.178714860,3.148410129\n1.179874608,3.148195208\n1.181036642,3.147980634\n1.182200966,3.147766407\n1.183367588,3.147552527\n1.184536515,3.147338992\n1.185707754,3.147125803\n1.186881311,3.146912958\n1.188057194,3.146700458\n1.189235409,3.146488301\n1.190415963,3.146276487\n1.191598863,3.146065016\n1.192784116,3.145853887\n1.193971730,3.145643100\n1.195161711,3.145432653\n1.196354066,3.145222547\n1.197548803,3.145012782\n1.198745929,3.144803355\n1.199945450,3.144594268\n1.201147374,3.144385520\n1.202351709,3.144177109\n1.203558461,3.143969036\n1.204767638,3.143761299\n1.205979246,3.143553899\n1.207193295,3.143346836\n1.208409790,3.143140107\n1.209628739,3.142933714\n1.210850150,3.142727655\n1.212074030,3.142521930\n1.213300387,3.142316538\n1.214529227,3.142111480\n1.215760560,3.141906753\n1.216994392,3.141702359\n1.218230730,3.141498297\n1.219469583,3.141294565\n1.220710959,3.141091164\n1.221954864,3.140888092\n1.223201307,3.140685351\n1.224450295,3.140482938\n1.225701837,3.140280854\n1.226955940,3.140079098\n1.228212611,3.139877669\n1.229471860,3.139676568\n1.230733693,3.139475793\n1.231998119,3.139275345\n1.233265146,3.139075222\n1.234534782,3.138875424\n1.235807034,3.138675951\n1.237081912,3.138476802\n1.238359422,3.138277977\n1.239639574,3.138079475\n1.240922375,3.137881296\n1.242207834,3.137683439\n1.243495959,3.137485904\n1.244786758,3.137288691\n1.246080239,3.137091798\n1.247376412,3.136895226\n1.248675284,3.136698974\n1.249976864,3.136503041\n1.251281160,3.136307428\n1.252588181,3.136112133\n1.253897935,3.135917156\n1.255210431,3.135722497\n1.256525678,3.135528155\n1.257843684,3.135334130\n1.259164457,3.135140421\n1.260488008,3.134947029\n1.261814344,3.134753951\n1.263143474,3.134561189\n1.264475406,3.134368741\n1.265810151,3.134176607\n1.267147717,3.133984786\n1.268488113,3.133793279\n1.269831347,3.133602085\n1.271177429,3.133411202\n1.272526368,3.133220632\n1.273878173,3.133030373\n1.275232852,3.132840425\n1.276590417,3.132650787\n1.277950874,3.132461460\n1.279314235,3.132272442\n1.280680507,3.132083733\n1.282049701,3.131895333\n1.283421826,3.131707241\n1.284796891,3.131519457\n1.286174905,3.131331981\n1.287555879,3.131144811\n1.288939822,3.130957949\n1.290326742,3.130771392\n1.291716651,3.130585141\n1.293109557,3.130399195\n1.294505471,3.130213554\n1.295904401,3.130028218\n1.297306359,3.129843185\n1.298711353,3.129658456\n1.300119394,3.129474030\n1.301530491,3.129289907\n1.302944654,3.129106087\n1.304361894,3.128922568\n1.305782220,3.128739350\n1.307205643,3.128556434\n1.308632173,3.128373818\n1.310061820,3.128191503\n1.311494593,3.128009487\n1.312930504,3.127827771\n1.314369563,3.127646353\n1.315811780,3.127465235\n1.317257165,3.127284414\n1.318705730,3.127103891\n1.320157483,3.126923665\n1.321612437,3.126743737\n1.323070601,3.126564105\n1.324531987,3.126384768\n1.325996604,3.126205728\n1.327464464,3.126026983\n1.328935577,3.125848533\n1.330409955,3.125670377\n1.331887608,3.125492515\n1.333368546,3.125314948\n1.334852782,3.125137673\n1.336340326,3.124960691\n1.337831189,3.124784002\n1.339325382,3.124607605\n1.340822916,3.124431499\n1.342323803,3.124255685\n1.343828054,3.124080162\n1.345335681,3.123904929\n1.346846693,3.123729986\n1.348361104,3.123555333\n1.349878924,3.123380970\n1.351400166,3.123206895\n1.352924839,3.123033109\n1.354452957,3.122859611\n1.355984531,3.122686401\n1.357519573,3.122513479\n1.359058094,3.122340843\n1.360600106,3.122168494\n1.362145622,3.121996431\n1.363694652,3.121824654\n1.365247210,3.121653163\n1.366803307,3.121481957\n1.368362955,3.121311035\n1.369926166,3.121140398\n1.371492954,3.120970045\n1.373063329,3.120799975\n1.374637305,3.120630189\n1.376214893,3.120460686\n1.377796106,3.120291465\n1.379380958,3.120122526\n1.380969459,3.119953869\n1.382561623,3.119785493\n1.384157463,3.119617398\n1.385756991,3.119449584\n1.387360221,3.119282050\n1.388967164,3.119114796\n1.390577834,3.118947822\n1.392192244,3.118781126\n1.393810407,3.118614710\n1.395432335,3.118448572\n1.397058043,3.118282712\n1.398687544,3.118117129\n1.400320850,3.117951824\n1.401957975,3.117786796\n1.403598932,3.117622045\n1.405243736,3.117457570\n1.406892399,3.117293371\n1.408544934,3.117129447\n1.410201357,3.116965799\n1.411861680,3.116802425\n1.413525917,3.116639326\n1.415194082,3.116476502\n1.416866190,3.116313950\n1.418542253,3.116151673\n1.420222286,3.115989668\n1.421906304,3.115827936\n1.423594320,3.115666477\n1.425286348,3.115505289\n1.426982404,3.115344374\n1.428682501,3.115183729\n1.430386653,3.115023356\n1.432094876,3.114863253\n1.433807184,3.114703421\n1.435523592,3.114543858\n1.437244113,3.114384566\n1.438968764,3.114225542\n1.440697559,3.114066787\n1.442430513,3.113908301\n1.444167641,3.113750084\n1.445908958,3.113592134\n1.447654480,3.113434452\n1.449404221,3.113277037\n1.451158196,3.113119889\n1.452916422,3.112963007\n1.454678914,3.112806392\n1.456445687,3.112650043\n1.458216757,3.112493959\n1.459992139,3.112338140\n1.461771850,3.112182587\n1.463555905,3.112027298\n1.465344320,3.111872273\n1.467137111,3.111717512\n1.468934294,3.111563015\n1.470735886,3.111408781\n1.472541902,3.111254810\n1.474352359,3.111101102\n1.476167274,3.110947656\n1.477986662,3.110794472\n1.479810541,3.110641549\n1.481638926,3.110488888\n1.483471836,3.110336488\n1.485309286,3.110184349\n1.487151293,3.110032470\n1.488997875,3.109880851\n1.490849048,3.109729491\n1.492704830,3.109578392\n1.494565237,3.109427551\n1.496430288,3.109276969\n1.498300000,3.109126645\n1.500174389,3.108976580\n1.502053474,3.108826772\n1.503937273,3.108677222\n1.505825802,3.108527930\n1.507719080,3.108378894\n1.509617126,3.108230114\n1.511519956,3.108081591\n1.513427589,3.107933324\n1.515340043,3.107785313\n1.517257337,3.107637557\n1.519179488,3.107490056\n1.521106516,3.107342809\n1.523038439,3.107195818\n1.524975276,3.107049080\n1.526917045,3.106902596\n1.528863765,3.106756365\n1.530815455,3.106610388\n1.532772135,3.106464664\n1.534733823,3.106319192\n1.536700539,3.106173973\n1.538672302,3.106029005\n1.540649131,3.105884290\n1.542631047,3.105739826\n1.544618068,3.105595612\n1.546610214,3.105451650\n1.548607506,3.105307938\n1.550609964,3.105164477\n1.552617606,3.105021265\n1.554630454,3.104878303\n1.556648528,3.104735590\n1.558671848,3.104593127\n1.560700434,3.104450912\n1.562734308,3.104308945\n1.564773490,3.104167227\n1.566818000,3.104025757\n1.568867860,3.103884534\n1.570923091,3.103743559\n1.572983714,3.103602830\n1.575049749,3.103462349\n1.577121220,3.103322113\n1.579198145,3.103182124\n1.581280549,3.103042381\n1.583368451,3.102902883\n1.585461875,3.102763631\n1.587560841,3.102624624\n1.589665373,3.102485861\n1.591775491,3.102347343\n1.593891219,3.102209069\n1.596012578,3.102071039\n1.598139592,3.101933252\n1.600272283,3.101795709\n1.602410674,3.101658409\n1.604554787,3.101521352\n1.606704645,3.101384537\n1.608860273,3.101247965\n1.611021692,3.101111634\n1.613188927,3.100975545\n1.615362000,3.100839698\n1.617540936,3.100704091\n1.619725758,3.100568726\n1.621916490,3.100433601\n1.624113156,3.100298716\n1.626315781,3.100164071\n1.628524388,3.100029667\n1.630739002,3.099895501\n1.632959647,3.099761575\n1.635186349,3.099627888\n1.637419131,3.099494439\n1.639658020,3.099361229\n1.641903039,3.099228257\n1.644154215,3.099095523\n1.646411572,3.098963027\n1.648675136,3.098830768\n1.650944933,3.098698746\n1.653220988,3.098566961\n1.655503328,3.098435413\n1.657791978,3.098304100\n1.660086964,3.098173024\n1.662388314,3.098042184\n1.664696053,3.097911579\n1.667010209,3.097781209\n1.669330807,3.097651075\n1.671657875,3.097521175\n1.673991440,3.097391510\n1.676331530,3.097262078\n1.678678171,3.097132881\n1.681031391,3.097003918\n1.683391218,3.096875188\n1.685757680,3.096746691\n1.688130805,3.096618427\n1.690510620,3.096490396\n1.692897155,3.096362598\n1.695290438,3.096235031\n1.697690497,3.096107697\n1.700097361,3.095980594\n1.702511060,3.095853722\n1.704931622,3.095727082\n1.707359077,3.095600673\n1.709793454,3.095474495\n1.712234782,3.095348546\n1.714683093,3.095222829\n1.717138415,3.095097341\n1.719600779,3.094972082\n1.722070215,3.094847054\n1.724546754,3.094722254\n1.727030426,3.094597683\n1.729521262,3.094473342\n1.732019294,3.094349228\n1.734524552,3.094225343\n1.737037068,3.094101686\n1.739556874,3.093978257\n1.742084000,3.093855055\n1.744618480,3.093732080\n1.747160346,3.093609333\n1.749709629,3.093486812\n1.752266362,3.093364518\n1.754830578,3.093242450\n1.757402310,3.093120608\n1.759981591,3.092998992\n1.762568454,3.092877602\n1.765162932,3.092756437\n1.767765060,3.092635497\n1.770374872,3.092514782\n1.772992400,3.092394292\n1.775617680,3.092274026\n1.778250746,3.092153985\n1.780891633,3.092034167\n1.783540376,3.091914573\n1.786197009,3.091795203\n1.788861568,3.091676056\n1.791534089,3.091557131\n1.794214607,3.091438430\n1.796903159,3.091319952\n1.799599780,3.091201695\n1.802304507,3.091083661\n1.805017376,3.090965849\n1.807738425,3.090848258\n1.810467689,3.090730889\n1.813205208,3.090613741\n1.815951017,3.090496814\n1.818705155,3.090380108\n1.821467660,3.090263623\n1.824238570,3.090147357\n1.827017923,3.090031312\n1.829805759,3.089915487\n1.832602115,3.089799882\n1.835407031,3.089684495\n1.838220546,3.089569328\n1.841042701,3.089454381\n1.843873534,3.089339651\n1.846713087,3.089225141\n1.849561398,3.089110849\n1.852418509,3.088996774\n1.855284461,3.088882918\n1.858159295,3.088769280\n1.861043052,3.088655859\n1.863935774,3.088542655\n1.866837503,3.088429668\n1.869748280,3.088316898\n1.872668148,3.088204345\n1.875597150,3.088092008\n1.878535329,3.087979887\n1.881482728,3.087867982\n1.884439390,3.087756293\n1.887405360,3.087644820\n1.890380680,3.087533562\n1.893365396,3.087422519\n1.896359552,3.087311691\n1.899363193,3.087201077\n1.902376364,3.087090679\n1.905399110,3.086980494\n1.908431478,3.086870524\n1.911473513,3.086760767\n1.914525261,3.086651224\n1.917586769,3.086541895\n1.920658084,3.086432778\n1.923739254,3.086323875\n1.926830325,3.086215185\n1.929931345,3.086106707\n1.933042363,3.085998442\n1.936163427,3.085890389\n1.939294586,3.085782548\n1.942435889,3.085674918\n1.945587385,3.085567501\n1.948749123,3.085460295\n1.951921155,3.085353300\n1.955103530,3.085246516\n1.958296299,3.085139943\n1.961499512,3.085033580\n1.964713222,3.084927428\n1.967937480,3.084821486\n1.971172338,3.084715755\n1.974417848,3.084610233\n1.977674063,3.084504920\n1.980941037,3.084399817\n1.984218821,3.084294924\n1.987507471,3.084190239\n1.990807040,3.084085763\n1.994117583,3.083981496\n1.997439155,3.083877438\n2.000771811,3.083773587\n2.004115606,3.083669945\n2.007470596,3.083566510\n2.010836838,3.083463284\n2.014214388,3.083360264\n2.017603304,3.083257452\n2.021003643,3.083154847\n2.024415462,3.083052450\n2.027838821,3.082950258\n2.031273777,3.082848274\n2.034720390,3.082746495\n2.038178719,3.082644923\n2.041648824,3.082543557\n2.045130765,3.082442397\n2.048624603,3.082341442\n2.052130399,3.082240693\n2.055648214,3.082140148\n2.059178111,3.082039809\n2.062720152,3.081939675\n2.066274399,3.081839746\n2.069840916,3.081740021\n2.073419766,3.081640500\n2.077011013,3.081541183\n2.080614723,3.081442071\n2.084230959,3.081343162\n2.087859788,3.081244456\n2.091501275,3.081145954\n2.095155487,3.081047656\n2.098822490,3.080949560\n2.102502352,3.080851667\n2.106195140,3.080753977\n2.109900923,3.080656489\n2.113619769,3.080559204\n2.117351748,3.080462121\n2.121096929,3.080365240\n2.124855383,3.080268560\n2.128627179,3.080172082\n2.132412391,3.080075806\n2.136211088,3.079979731\n2.140023343,3.079883857\n2.143849229,3.079788183\n2.147688820,3.079692711\n2.151542188,3.079597439\n2.155409409,3.079502368\n2.159290556,3.079407496\n2.163185706,3.079312825\n2.167094935,3.079218354\n2.171018318,3.079124082\n2.174955933,3.079030010\n2.178907858,3.078936137\n2.182874170,3.078842463\n2.186854948,3.078748989\n2.190850272,3.078655713\n2.194860221,3.078562636\n2.198884876,3.078469757\n2.202924318,3.078377077\n2.206978628,3.078284595\n2.211047890,3.078192311\n2.215132185,3.078100224\n2.219231597,3.078008336\n2.223346210,3.077916645\n2.227476109,3.077825151\n2.231621380,3.077733854\n2.235782108,3.077642755\n2.239958379,3.077551852\n2.244150282,3.077461146\n2.248357904,3.077370636\n2.252581333,3.077280323\n2.256820659,3.077190206\n2.261075972,3.077100285\n2.265347362,3.077010560\n2.269634922,3.076921030\n2.273938741,3.076831696\n2.278258914,3.076742558\n2.282595534,3.076653614\n2.286948695,3.076564866\n2.291318491,3.076476313\n2.295705018,3.076387954\n2.300108373,3.076299790\n2.304528653,3.076211820\n2.308965954,3.076124045\n2.313420377,3.076036463\n2.317892019,3.075949076\n2.322380981,3.075861883\n2.326887365,3.075774883\n2.331411271,3.075688076\n2.335952801,3.075601463\n2.340512060,3.075515043\n2.345089151,3.075428816\n2.349684179,3.075342782\n2.354297250,3.075256941\n2.358928469,3.075171292\n2.363577945,3.075085836\n2.368245786,3.075000572\n2.372932100,3.074915500\n2.377636997,3.074830620\n2.382360589,3.074745931\n2.387102987,3.074661435\n2.391864302,3.074577129\n2.396644650,3.074493016\n2.401444144,3.074409093\n2.406262899,3.074325361\n2.411101032,3.074241821\n2.415958660,3.074158471\n2.420835900,3.074075312\n2.425732872,3.073992343\n2.430649696,3.073909564\n2.435586493,3.073826976\n2.440543384,3.073744577\n2.445520493,3.073662369\n2.450517943,3.073580350\n2.455535860,3.073498521\n2.460574370,3.073416881\n2.465633599,3.073335431\n2.470713676,3.073254169\n2.475814729,3.073173097\n2.480936889,3.073092213\n2.486080288,3.073011519\n2.491245057,3.072931013\n2.496431330,3.072850695\n2.501639242,3.072770565\n2.506868928,3.072690624\n2.512120525,3.072610871\n2.517394171,3.072531305\n2.522690006,3.072451927\n2.528008169,3.072372737\n2.533348802,3.072293735\n2.538712049,3.072214919\n2.544098052,3.072136291\n2.549506957,3.072057850\n2.554938910,3.071979595\n2.560394059,3.071901528\n2.565872553,3.071823647\n2.571374542,3.071745953\n2.576900178,3.071668445\n2.582449613,3.071591123\n2.588023001,3.071513987\n2.593620498,3.071437037\n2.599242260,3.071360273\n2.604888447,3.071283694\n2.610559216,3.071207302\n2.616254729,3.071131094\n2.621975149,3.071055072\n2.627720639,3.070979235\n2.633491364,3.070903583\n2.639287492,3.070828116\n2.645109189,3.070752833\n2.650956626,3.070677735\n2.656829973,3.070602822\n2.662729404,3.070528093\n2.668655092,3.070453548\n2.674607213,3.070379188\n2.680585944,3.070305011\n2.686591465,3.070231018\n2.692623956,3.070157209\n2.698683598,3.070083583\n2.704770575,3.070010141\n2.710885074,3.069936882\n2.717027280,3.069863806\n2.723197384,3.069790914\n2.729395574,3.069718204\n2.735622044,3.069645677\n2.741876987,3.069573333\n2.748160599,3.069501171\n2.754473078,3.069429192\n2.760814623,3.069357395\n2.767185436,3.069285780\n2.773585718,3.069214348\n2.780015677,3.069143097\n2.786475517,3.069072028\n2.792965448,3.069001141\n2.799485681,3.068930435\n2.806036429,3.068859911\n2.812617905,3.068789568\n2.819230328,3.068719406\n2.825873915,3.068649426\n2.832548888,3.068579626\n2.839255469,3.068510007\n2.845993884,3.068440569\n2.852764360,3.068371312\n2.859567125,3.068302235\n2.866402412,3.068233338\n2.873270455,3.068164621\n2.880171489,3.068096085\n2.887105752,3.068027729\n2.894073486,3.067959552\n2.901074933,3.067891556\n2.908110338,3.067823739\n2.915179950,3.067756101\n2.922284018,3.067688643\n2.929422794,3.067621364\n2.936596535,3.067554265\n2.943805496,3.067487344\n2.951049939,3.067420603\n2.958330125,3.067354040\n2.965646320,3.067287656\n2.972998793,3.067221451\n2.980387812,3.067155424\n2.987813652,3.067089575\n2.995276589,3.067023905\n3.002776900,3.066958413\n3.010314868,3.066893099\n3.017890777,3.066827963\n3.025504914,3.066763005\n3.033157570,3.066698225\n3.040849036,3.066633622\n3.048579609,3.066569196\n3.056349589,3.066504948\n3.064159276,3.066440878\n3.072008978,3.066376984\n3.079899000,3.066313267\n3.087829656,3.066249728\n3.095801260,3.066186365\n3.103814130,3.066123179\n3.111868587,3.066060170\n3.119964956,3.065997337\n3.128103564,3.065934680\n3.136284743,3.065872200\n3.144508829,3.065809896\n3.152776158,3.065747768\n3.161087075,3.065685817\n3.169441923,3.065624041\n3.177841052,3.065562440\n3.186284816,3.065501016\n3.194773571,3.065439767\n3.203307677,3.065378693\n3.211887499,3.065317795\n3.220513405,3.065257072\n3.229185768,3.065196524\n3.237904964,3.065136152\n3.246671373,3.065075954\n3.255485380,3.065015931\n3.264347374,3.064956083\n3.273257746,3.064896409\n3.282216896,3.064836910\n3.291225224,3.064777586\n3.300283136,3.064718435\n3.309391043,3.064659459\n3.318549360,3.064600657\n3.327758507,3.064542030\n3.337018908,3.064483576\n3.346330991,3.064425296\n3.355695192,3.064367189\n3.365111948,3.064309257\n3.374581704,3.064251498\n3.384104907,3.064193912\n3.393682013,3.064136499\n3.403313479,3.064079260\n3.412999770,3.064022194\n3.422741356,3.063965302\n3.432538710,3.063908582\n3.442392315,3.063852035\n3.452302654,3.063795660\n3.462270220,3.063739459\n3.472295510,3.063683430\n3.482379027,3.063627573\n3.492521279,3.063571889\n3.502722781,3.063516377\n3.512984055,3.063461038\n3.523305626,3.063405870\n3.533688027,3.063350875\n3.544131799,3.063296051\n3.554637487,3.063241400\n3.565205643,3.063186920\n3.575836825,3.063132611\n3.586531601,3.063078475\n3.597290541,3.063024509\n3.608114224,3.062970715\n3.619003238,3.062917093\n3.629958176,3.062863641\n3.640979637,3.062810361\n3.652068230,3.062757252\n3.663224570,3.062704313\n3.674449279,3.062651546\n3.685742988,3.062598949\n3.697106336,3.062546523\n3.708539968,3.062494268\n3.720044539,3.062442183\n3.731620710,3.062390268\n3.743269152,3.062338524\n3.754990545,3.062286950\n3.766785575,3.062235546\n3.778654939,3.062184312\n3.790599341,3.062133248\n3.802619496,3.062082354\n3.814716126,3.062031630\n3.826889963,3.061981076\n3.839141750,3.061930691\n3.851472237,3.061880476\n3.863882185,3.061830430\n3.876372364,3.061780553\n3.888943555,3.061730846\n3.901596549,3.061681308\n3.914332147,3.061631940\n3.927151160,3.061582740\n3.940054411,3.061533709\n3.953042733,3.061484847\n3.966116969,3.061436154\n3.979277976,3.061387630\n3.992526619,3.061339274\n4.005863777,3.061291087\n4.019290341,3.061243068\n4.032807211,3.061195218\n4.046415302,3.061147536\n4.060115542,3.061100023\n4.073908868,3.061052677\n4.087796233,3.061005500\n4.101778602,3.060958490\n4.115856953,3.060911649\n4.130032278,3.060864975\n4.144305582,3.060818469\n4.158677885,3.060772131\n4.173150220,3.060725961\n4.187723635,3.060679958\n4.202399193,3.060634122\n4.217177972,3.060588454\n4.232061064,3.060542953\n4.247049577,3.060497620\n4.262144636,3.060452454\n4.277347381,3.060407454\n4.292658969,3.060362622\n4.308080571,3.060317957\n4.323613379,3.060273458\n4.339258600,3.060229127\n4.355017458,3.060184962\n4.370891196,3.060140963\n4.386881074,3.060097132\n4.402988372,3.060053466\n4.419214389,3.060009968\n4.435560441,3.059966635\n4.452027866,3.059923469\n4.468618019,3.059880469\n4.485332280,3.059837635\n4.502172044,3.059794968\n4.519138732,3.059752466\n4.536233783,3.059710130\n4.553458660,3.059667960\n4.570814848,3.059625956\n4.588303853,3.059584118\n4.605927206,3.059542445\n4.623686462,3.059500938\n4.641583197,3.059459597\n4.659619016,3.059418420\n4.677795544,3.059377410\n4.696114437,3.059336564\n4.714577372,3.059295884\n4.733186056,3.059255369\n4.751942220,3.059215019\n4.770847626,3.059174834\n4.789904061,3.059134814\n4.809113343,3.059094959\n4.828477318,3.059055269\n4.847997863,3.059015744\n4.867676883,3.058976383\n4.887516316,3.058937187\n4.907518133,3.058898156\n4.927684334,3.058859289\n4.948016955,3.058820587\n4.968518064,3.058782049\n4.989189764,3.058743675\n5.010034194,3.058705466\n5.031053527,3.058667421\n5.052249974,3.058629540\n5.073625784,3.058591823\n5.095183242,3.058554270\n5.116924673,3.058516881\n5.138852444,3.058479656\n5.160968959,3.058442595\n5.183276667,3.058405697\n5.205778057,3.058368964\n5.228475662,3.058332394\n5.251372061,3.058295987\n5.274469877,3.058259744\n5.297771779,3.058223665\n5.321280483,3.058187749\n5.344998757,3.058151996\n5.368929413,3.058116407\n5.393075318,3.058080981\n5.417439388,3.058045718\n5.442024595,3.058010618\n5.466833963,3.057975682\n5.491870570,3.057940908\n5.517137555,3.057906297\n5.542638110,3.057871849\n5.568375491,3.057837564\n5.594353011,3.057803442\n5.620574047,3.057769483\n5.647042039,3.057735686\n5.673760493,3.057702052\n5.700732981,3.057668580\n5.727963142,3.057635271\n5.755454688,3.057602125\n5.783211400,3.057569140\n5.811237132,3.057536319\n5.839535815,3.057503659\n5.868111457,3.057471162\n5.896968142,3.057438827\n5.926110038,3.057406654\n5.955541393,3.057374643\n5.985266543,3.057342794\n6.015289908,3.057311107\n6.045615998,3.057279582\n6.076249416,3.057248219\n6.107194857,3.057217018\n6.138457112,3.057185978\n6.170041073,3.057155100\n6.201951730,3.057124384\n6.234194178,3.057093830\n6.266773620,3.057063437\n6.299695366,3.057033206\n6.332964840,3.057003136\n6.366587579,3.056973227\n6.400569242,3.056943480\n6.434915605,3.056913894\n6.469632573,3.056884470\n6.504726174,3.056855207\n6.540202573,3.056826105\n6.576068066,3.056797164\n6.612329090,3.056768384\n6.648992224,3.056739765\n6.686064195,3.056711307\n6.723551879,3.056683011\n6.761462308,3.056654875\n6.799802673,3.056626900\n6.838580330,3.056599086\n6.877802804,3.056571432\n6.917477791,3.056543939\n6.957613169,3.056516607\n6.998216998,3.056489436\n7.039297528,3.056462425\n7.080863202,3.056435575\n7.122922667,3.056408885\n7.165484773,3.056382356\n7.208558586,3.056355987\n7.252153389,3.056329778\n7.296278692,3.056303730\n7.340944238,3.056277842\n7.386160009,3.056252115\n7.431936236,3.056226547\n7.478283403,3.056201140\n7.525212261,3.056175893\n7.572733828,3.056150806\n7.620859404,3.056125879\n7.669600580,3.056101112\n7.718969243,3.056076505\n7.768977588,3.056052058\n7.819638130,3.056027770\n7.870963711,3.056003643\n7.922967512,3.055979675\n7.975663067,3.055955868\n8.029064270,3.055932220\n8.083185390,3.055908731\n8.138041085,3.055885402\n8.193646413,3.055862233\n8.250016844,3.055839224\n8.307168281,3.055816374\n8.365117066,3.055793683\n8.423880004,3.055771152\n8.483474373,3.055748781\n8.543917946,3.055726568\n8.605229004,3.055704515\n8.667426356,3.055682622\n8.730529361,3.055660888\n8.794557945,3.055639313\n8.859532623,3.055617897\n8.925474519,3.055596640\n8.992405393,3.055575543\n9.060347662,3.055554604\n9.129324425,3.055533825\n9.199359490,3.055513205\n9.270477402,3.055492744\n9.342703470,3.055472441\n9.416063797,3.055452298\n9.490585316,3.055432314\n9.566295815,3.055412488\n9.643223979,3.055392822\n9.721399421,3.055373314\n9.800852724,3.055353965\n9.881615478,3.055334774\n9.963720323,3.055315743\n10.047200992,3.055296870\n10.132092361,3.055278156\n10.218430492,3.055259600\n10.306252687,3.055241203\n10.395597542,3.055222965\n10.486505004,3.055204885\n10.579016428,3.055186964\n10.673174642,3.055169201\n10.769024013,3.055151596\n10.866610515,3.055134150\n10.965981805,3.055116863\n11.067187298,3.055099734\n11.170278252,3.055082763\n11.275307851,3.055065950\n11.382331298,3.055049296\n11.491405914,3.055032800\n11.602591238,3.055016462\n11.715949133,3.055000283\n11.831543908,3.054984261\n11.949442432,3.054968398\n12.069714267,3.054952693\n12.192431803,3.054937146\n12.317670408,3.054921757\n12.445508575,3.054906526\n12.576028090,3.054891454\n12.709314209,3.054876539\n12.845455838,3.054861782\n12.984545735,3.054847183\n13.126680720,3.054832742\n13.271961898,3.054818459\n13.420494902,3.054804334\n13.572390145,3.054790367\n13.727763097,3.054776558\n13.886734576,3.054762906\n14.049431064,3.054749412\n14.215985039,3.054736076\n14.386535336,3.054722898\n14.561227535,3.054709878\n14.740214372,3.054697015\n14.923656188,3.054684310\n15.111721404,3.054671763\n15.304587043,3.054659373\n15.502439278,3.054647141\n15.705474037,3.054635066\n15.913897648,3.054623149\n16.127927538,3.054611390\n16.347792994,3.054599788\n16.573735973,3.054588344\n16.806012001,3.054577058\n17.044891130,3.054565928\n17.290658987,3.054554957\n17.543617915,3.054544142\n17.804088211,3.054533486\n18.072409481,3.054522986\n18.348942118,3.054512644\n18.634068914,3.054502460\n18.928196830,3.054492433\n19.231758935,3.054482563\n19.545216531,3.054472851\n19.869061493,3.054463296\n20.203818847,3.054453898\n20.550049604,3.054444657\n20.908353907,3.054435574\n21.279374492,3.054426648\n21.663800544,3.054417880\n22.062371967,3.054409268\n22.475884134,3.054400814\n22.905193190,3.054392517\n23.351221964,3.054384378\n23.814966595,3.054376395\n24.297503955,3.054368570\n24.800000000,3.054360902\n',
    # LiNbO3-o
    'n_LiNbO3-o_0p4-5um_Zelmon1997.csv': 'wl,n\n0.4000,2.4392710888511\n0.4460,2.3826994567492\n0.4920,2.3459402815479\n0.5380,2.3203020189062\n0.5840,2.3015128904905\n0.6300,2.287220566193\n0.6760,2.2760227958279\n0.7220,2.2670330279416\n0.7680,2.2596645861982\n0.8140,2.2535147727002\n0.8600,2.2482987307899\n0.9060,2.24380980766\n0.9520,2.2398948182521\n0.9980,2.2364380741758\n1.044,2.2333507676543\n1.090,2.2305637351395\n1.136,2.2280224148009\n1.182,2.2256832637004\n1.228,2.2235111675795\n1.274,2.221477538889\n1.320,2.2195589004292\n1.366,2.2177358170676\n1.412,2.2159920805567\n1.458,2.21431408081\n1.504,2.212690316199\n1.550,2.2111110086536\n1.596,2.2095677985792\n1.642,2.2080535011402\n1.688,2.2065619101394\n1.734,2.205087639119\n1.780,2.2036259917917\n1.826,2.2021728557532\n1.872,2.2007246147964\n1.918,2.1992780761864\n1.964,2.1978304100381\n2.010,2.1963790985403\n2.056,2.1949218932348\n2.102,2.193456778916\n2.148,2.1919819430024\n2.194,2.1904957494458\n2.240,2.1889967164262\n2.286,2.1874834972121\n2.332,2.1859548636832\n2.378,2.1844096920966\n2.424,2.1828469507544\n2.470,2.1812656892845\n2.516,2.1796650292974\n2.562,2.1780441562194\n2.608,2.1764023121335\n2.654,2.1747387894895\n2.700,2.1730529255605\n2.746,2.1713440975477\n2.792,2.1696117182458\n2.838,2.167855232196\n2.884,2.166074112264\n2.930,2.1642678565889\n2.976,2.1624359858568\n3.022,2.1605780408592\n3.068,2.1586935803015\n3.114,2.1567821788321\n3.160,2.1548434252655\n3.206,2.1528769209773\n3.252,2.1508822784511\n3.298,2.1488591199606\n3.344,2.1468070763704\n3.390,2.1447257860445\n3.436,2.142614893848\n3.482,2.1404740502349\n3.528,2.13830291041\n3.574,2.1361011335583\n3.620,2.1338683821357\n3.666,2.1316043212121\n3.712,2.1293086178639\n3.758,2.1269809406092\n3.804,2.1246209588821\n3.850,2.1222283425417\n3.896,2.1198027614123\n3.942,2.1173438848514\n3.988,2.1148513813436\n4.034,2.1123249181161\n4.080,2.1097641607744\n4.126,2.1071687729573\n4.172,2.1045384160059\n4.218,2.1018727486489\n4.264,2.0991714266998\n4.310,2.096434102765\n4.356,2.0936604259628\n4.402,2.0908500416506\n4.448,2.0880025911597\n4.494,2.085117711537\n4.540,2.0821950352922\n4.586,2.0792341901496\n4.632,2.0762347988045\n4.678,2.0731964786818\n4.724,2.0701188416977\n4.770,2.0670014940234\n4.816,2.0638440358494\n4.862,2.0606460611505\n4.908,2.0574071574511\n4.954,2.0541269055897\n5.000,2.0508048794821\n',
    # SiN
    'n_SiNnsto_wvl0p211-1p688_Beliaev_2022.csv': 'wl,n\n0.21140,2.52782\n0.21298,2.51768\n0.21456,2.50770\n0.21614,2.49788\n0.21772,2.48823\n0.21930,2.47874\n0.22089,2.46941\n0.22247,2.46025\n0.22405,2.45124\n0.22563,2.44239\n0.22721,2.43370\n0.22880,2.42517\n0.23038,2.41679\n0.23196,2.40856\n0.23354,2.40047\n0.23513,2.39254\n0.23671,2.38475\n0.23829,2.37711\n0.23987,2.36960\n0.24146,2.36223\n0.24304,2.35501\n0.24462,2.34791\n0.24621,2.34095\n0.24779,2.33412\n0.24937,2.32742\n0.25096,2.32085\n0.25254,2.31440\n0.25412,2.30808\n0.25571,2.30188\n0.25729,2.29580\n0.25887,2.28984\n0.26046,2.28400\n0.26204,2.27828\n0.26363,2.27267\n0.26521,2.26718\n0.26680,2.26180\n0.26838,2.25654\n0.26996,2.25138\n0.27155,2.24634\n0.27313,2.24141\n0.27472,2.23660\n0.27630,2.23189\n0.27789,2.22730\n0.27947,2.22282\n0.28106,2.21845\n0.28264,2.21420\n0.28423,2.21007\n0.28581,2.20606\n0.28740,2.20217\n0.28898,2.19842\n0.29057,2.19484\n0.29215,2.19141\n0.29374,2.18811\n0.29533,2.18492\n0.29691,2.18183\n0.29850,2.17883\n0.30008,2.17592\n0.30167,2.17309\n0.30325,2.17034\n0.30484,2.16766\n0.30643,2.16506\n0.30801,2.16252\n0.30960,2.16004\n0.31119,2.15763\n0.31277,2.15527\n0.31436,2.15297\n0.31595,2.15073\n0.31753,2.14853\n0.31912,2.14639\n0.32070,2.14429\n0.32229,2.14224\n0.32388,2.14024\n0.32547,2.13828\n0.32705,2.13636\n0.32864,2.13448\n0.33023,2.13264\n0.33181,2.13083\n0.33340,2.12907\n0.33499,2.12734\n0.33658,2.12564\n0.33816,2.12398\n0.33975,2.12235\n0.34134,2.12075\n0.34292,2.11918\n0.34451,2.11764\n0.34610,2.11614\n0.34769,2.11465\n0.34928,2.11320\n0.35086,2.11177\n0.35245,2.11037\n0.35404,2.10900\n0.35563,2.10764\n0.35721,2.10632\n0.35880,2.10501\n0.36039,2.10373\n0.36198,2.10247\n0.36357,2.10123\n0.36515,2.10001\n0.36674,2.09882\n0.36833,2.09764\n0.36992,2.09648\n0.37151,2.09534\n0.37310,2.09422\n0.37468,2.09312\n0.37627,2.09204\n0.37786,2.09097\n0.37945,2.08992\n0.38104,2.08889\n0.38263,2.08787\n0.38422,2.08687\n0.38581,2.08589\n0.38739,2.08492\n0.38898,2.08396\n0.39057,2.08302\n0.39216,2.08209\n0.39375,2.08118\n0.39534,2.08028\n0.39693,2.07939\n0.39852,2.07852\n0.40011,2.07766\n0.40169,2.07681\n0.40328,2.07598\n0.40487,2.07515\n0.40646,2.07434\n0.40805,2.07354\n0.40964,2.07275\n0.41123,2.07197\n0.41282,2.07121\n0.41441,2.07045\n0.41600,2.06970\n0.41759,2.06897\n0.41918,2.06824\n0.42077,2.06753\n0.42235,2.06682\n0.42394,2.06612\n0.42553,2.06544\n0.42712,2.06476\n0.42871,2.06409\n0.43030,2.06343\n0.43189,2.06277\n0.43348,2.06213\n0.43507,2.06150\n0.43666,2.06087\n0.43825,2.06025\n0.43984,2.05964\n0.44143,2.05903\n0.44302,2.05844\n0.44461,2.05785\n0.44620,2.05727\n0.44779,2.05669\n0.44938,2.05613\n0.45097,2.05557\n0.45256,2.05501\n0.45415,2.05447\n0.45574,2.05393\n0.45733,2.05340\n0.45892,2.05287\n0.46051,2.05235\n0.46210,2.05183\n0.46369,2.05133\n0.46528,2.05082\n0.46687,2.05033\n0.46846,2.04984\n0.47005,2.04935\n0.47164,2.04887\n0.47323,2.04840\n0.47482,2.04793\n0.47641,2.04747\n0.47800,2.04701\n0.47959,2.04656\n0.48118,2.04611\n0.48277,2.04567\n0.48436,2.04523\n0.48595,2.04480\n0.48754,2.04437\n0.48913,2.04395\n0.49072,2.04353\n0.49231,2.04312\n0.49390,2.04271\n0.49549,2.04230\n0.49708,2.04190\n0.49867,2.04151\n0.50026,2.04111\n0.50185,2.04073\n0.50344,2.04034\n0.50503,2.03996\n0.50662,2.03959\n0.50821,2.03922\n0.50980,2.03885\n0.51139,2.03849\n0.51298,2.03813\n0.51457,2.03777\n0.51616,2.03742\n0.51775,2.03707\n0.51934,2.03672\n0.52093,2.03638\n0.52252,2.03604\n0.52411,2.03571\n0.52569,2.03538\n0.52728,2.03505\n0.52887,2.03472\n0.53046,2.03440\n0.53205,2.03408\n0.53364,2.03377\n0.53523,2.03346\n0.53682,2.03315\n0.53841,2.03284\n0.54000,2.03254\n0.54159,2.03224\n0.54318,2.03194\n0.54477,2.03165\n0.54636,2.03135\n0.54795,2.03106\n0.54954,2.03078\n0.55113,2.03050\n0.55272,2.03022\n0.55431,2.02994\n0.55590,2.02966\n0.55749,2.02939\n0.55908,2.02912\n0.56067,2.02885\n0.56226,2.02859\n0.56385,2.02832\n0.56544,2.02806\n0.56703,2.02781\n0.56861,2.02755\n0.57020,2.02730\n0.57179,2.02705\n0.57338,2.02680\n0.57497,2.02655\n0.57656,2.02631\n0.57815,2.02607\n0.57974,2.02583\n0.58133,2.02559\n0.58292,2.02535\n0.58451,2.02512\n0.58610,2.02489\n0.58768,2.02466\n0.58927,2.02443\n0.59086,2.02421\n0.59245,2.02398\n0.59404,2.02376\n0.59563,2.02354\n0.59722,2.02332\n0.59881,2.02311\n0.60039,2.02289\n0.60198,2.02268\n0.60357,2.02247\n0.60516,2.02226\n0.60675,2.02206\n0.60834,2.02185\n0.60993,2.02165\n0.61151,2.02145\n0.61310,2.02125\n0.61469,2.02105\n0.61628,2.02086\n0.61787,2.02066\n0.61946,2.02047\n0.62104,2.02028\n0.62263,2.02009\n0.62422,2.01990\n0.62581,2.01971\n0.62740,2.01953\n0.62898,2.01934\n0.63057,2.01916\n0.63216,2.01898\n0.63375,2.01880\n0.63533,2.01862\n0.63692,2.01844\n0.63851,2.01827\n0.64010,2.01810\n0.64168,2.01792\n0.64327,2.01775\n0.64486,2.01758\n0.64645,2.01742\n0.64803,2.01725\n0.64962,2.01708\n0.65121,2.01692\n0.65280,2.01676\n0.65438,2.01659\n0.65597,2.01643\n0.65756,2.01627\n0.65914,2.01612\n0.66073,2.01596\n0.66232,2.01580\n0.66390,2.01565\n0.66549,2.01550\n0.66708,2.01534\n0.66866,2.01519\n0.67025,2.01504\n0.67184,2.01490\n0.67342,2.01475\n0.67501,2.01460\n0.67659,2.01446\n0.67818,2.01431\n0.67977,2.01417\n0.68135,2.01403\n0.68294,2.01389\n0.68452,2.01375\n0.68611,2.01361\n0.68770,2.01347\n0.68928,2.01333\n0.69087,2.01320\n0.69245,2.01306\n0.69404,2.01293\n0.69562,2.01280\n0.69721,2.01266\n0.69879,2.01253\n0.70038,2.01240\n0.70196,2.01227\n0.70355,2.01215\n0.70513,2.01202\n0.70672,2.01189\n0.70830,2.01177\n0.70989,2.01164\n0.71147,2.01152\n0.71306,2.01140\n0.71464,2.01127\n0.71623,2.01115\n0.71781,2.01103\n0.71940,2.01091\n0.72098,2.01080\n0.72256,2.01068\n0.72415,2.01056\n0.72573,2.01044\n0.72732,2.01033\n0.72890,2.01022\n0.73048,2.01010\n0.73207,2.00999\n0.73365,2.00988\n0.73523,2.00977\n0.73682,2.00965\n0.73840,2.00955\n0.73998,2.00944\n0.74157,2.00933\n0.74315,2.00922\n0.74473,2.00911\n0.74631,2.00901\n0.74790,2.00890\n0.74948,2.00880\n0.75106,2.00869\n0.75264,2.00859\n0.75423,2.00849\n0.75581,2.00839\n0.75739,2.00828\n0.75897,2.00818\n0.76056,2.00808\n0.76214,2.00798\n0.76372,2.00789\n0.76530,2.00779\n0.76688,2.00769\n0.76846,2.00759\n0.77004,2.00750\n0.77163,2.00740\n0.77321,2.00731\n0.77479,2.00721\n0.77637,2.00712\n0.77795,2.00703\n0.77953,2.00693\n0.78111,2.00684\n0.78269,2.00675\n0.78427,2.00666\n0.78585,2.00657\n0.78743,2.00648\n0.78901,2.00639\n0.79059,2.00630\n0.79217,2.00622\n0.79375,2.00613\n0.79533,2.00604\n0.79691,2.00596\n0.79849,2.00587\n0.80007,2.00578\n0.80165,2.00570\n0.80323,2.00562\n0.80481,2.00553\n0.80639,2.00545\n0.80797,2.00537\n0.80955,2.00529\n0.81113,2.00520\n0.81270,2.00512\n0.81428,2.00504\n0.81586,2.00496\n0.81744,2.00488\n0.81902,2.00480\n0.82059,2.00473\n0.82217,2.00465\n0.82375,2.00457\n0.82533,2.00449\n0.82691,2.00442\n0.82848,2.00434\n0.83006,2.00426\n0.83164,2.00419\n0.83321,2.00411\n0.83479,2.00404\n0.83637,2.00397\n0.83794,2.00389\n0.83952,2.00382\n0.84110,2.00375\n0.84267,2.00367\n0.84425,2.00360\n0.84583,2.00353\n0.84740,2.00346\n0.84898,2.00339\n0.85055,2.00332\n0.85213,2.00325\n0.85370,2.00318\n0.85528,2.00311\n0.85686,2.00304\n0.85843,2.00298\n0.86001,2.00291\n0.86158,2.00284\n0.86315,2.00277\n0.86473,2.00271\n0.86630,2.00264\n0.86788,2.00258\n0.86945,2.00251\n0.87103,2.00244\n0.87260,2.00238\n0.87417,2.00232\n0.87575,2.00225\n0.87732,2.00219\n0.87889,2.00213\n0.88047,2.00206\n0.88204,2.00200\n0.88361,2.00194\n0.88519,2.00188\n0.88676,2.00181\n0.88833,2.00175\n0.88990,2.00169\n0.89148,2.00163\n0.89305,2.00157\n0.89462,2.00151\n0.89619,2.00145\n0.89776,2.00139\n0.89934,2.00134\n0.90091,2.00128\n0.90248,2.00122\n0.90405,2.00116\n0.90562,2.00110\n0.90719,2.00105\n0.90876,2.00099\n0.91033,2.00093\n0.91190,2.00088\n0.91347,2.00082\n0.91504,2.00076\n0.91661,2.00071\n0.91818,2.00065\n0.91975,2.00060\n0.92132,2.00055\n0.92289,2.00049\n0.92446,2.00044\n0.92603,2.00038\n0.92760,2.00033\n0.92917,2.00028\n0.93074,2.00022\n0.93230,2.00017\n0.93387,2.00012\n0.93544,2.00007\n0.93701,2.00002\n0.93858,1.99996\n0.94014,1.99991\n0.94171,1.99986\n0.94328,1.99981\n0.94485,1.99976\n0.94641,1.99971\n0.94798,1.99966\n0.94955,1.99961\n0.95111,1.99956\n0.95268,1.99951\n0.95425,1.99947\n0.95581,1.99942\n0.95738,1.99937\n0.95894,1.99932\n0.96051,1.99927\n0.96207,1.99923\n0.96364,1.99918\n0.96520,1.99913\n0.96677,1.99908\n0.96833,1.99904\n0.96990,1.99899\n0.97146,1.99895\n0.97303,1.99890\n0.97459,1.99885\n0.97616,1.99881\n0.97772,1.99876\n0.97928,1.99872\n0.98085,1.99867\n0.98241,1.99863\n0.98397,1.99859\n0.98554,1.99854\n0.98710,1.99850\n0.98866,1.99845\n0.99022,1.99841\n0.99179,1.99837\n0.99335,1.99832\n0.99491,1.99828\n0.99647,1.99824\n0.99803,1.99820\n0.99959,1.99816\n1.01061,1.99786\n1.01400,1.99778\n1.01740,1.99769\n1.02080,1.99760\n1.02419,1.99752\n1.02759,1.99743\n1.03099,1.99735\n1.03439,1.99727\n1.03778,1.99719\n1.04118,1.99710\n1.04458,1.99702\n1.04798,1.99694\n1.05138,1.99687\n1.05479,1.99679\n1.05819,1.99671\n1.06159,1.99663\n1.06499,1.99656\n1.06839,1.99648\n1.07180,1.99641\n1.07520,1.99634\n1.07860,1.99626\n1.08201,1.99619\n1.08541,1.99612\n1.08882,1.99605\n1.09223,1.99598\n1.09563,1.99591\n1.09904,1.99584\n1.10245,1.99577\n1.10585,1.99571\n1.10926,1.99564\n1.11267,1.99557\n1.11608,1.99551\n1.11949,1.99544\n1.12290,1.99538\n1.12631,1.99531\n1.12972,1.99525\n1.13313,1.99519\n1.13654,1.99512\n1.13996,1.99506\n1.14337,1.99500\n1.14678,1.99494\n1.15020,1.99488\n1.15361,1.99482\n1.15702,1.99476\n1.16044,1.99471\n1.16385,1.99465\n1.16727,1.99459\n1.17069,1.99453\n1.17410,1.99448\n1.17752,1.99442\n1.18094,1.99437\n1.18436,1.99431\n1.18777,1.99426\n1.19119,1.99420\n1.19461,1.99415\n1.19803,1.99410\n1.20145,1.99404\n1.20487,1.99399\n1.20829,1.99394\n1.21172,1.99389\n1.21514,1.99384\n1.21856,1.99379\n1.22198,1.99374\n1.22541,1.99369\n1.22883,1.99364\n1.23225,1.99359\n1.23568,1.99354\n1.23910,1.99349\n1.24253,1.99345\n1.24596,1.99340\n1.24938,1.99335\n1.25281,1.99331\n1.25624,1.99326\n1.25966,1.99322\n1.26309,1.99317\n1.26652,1.99313\n1.26995,1.99308\n1.27338,1.99304\n1.27681,1.99299\n1.28024,1.99295\n1.28367,1.99291\n1.28710,1.99286\n1.29054,1.99282\n1.29397,1.99278\n1.29740,1.99274\n1.30083,1.99270\n1.30427,1.99266\n1.30770,1.99261\n1.31114,1.99257\n1.31457,1.99253\n1.31801,1.99249\n1.32144,1.99245\n1.32488,1.99242\n1.32832,1.99238\n1.33175,1.99234\n1.33519,1.99230\n1.33863,1.99226\n1.34207,1.99222\n1.34551,1.99219\n1.34895,1.99215\n1.35239,1.99211\n1.35583,1.99208\n1.35927,1.99204\n1.36271,1.99200\n1.36615,1.99197\n1.36959,1.99193\n1.37303,1.99190\n1.37648,1.99186\n1.37992,1.99183\n1.38336,1.99179\n1.38681,1.99176\n1.39025,1.99173\n1.39370,1.99169\n1.39714,1.99166\n1.40059,1.99163\n1.40404,1.99159\n1.40748,1.99156\n1.41093,1.99153\n1.41438,1.99150\n1.41783,1.99146\n1.42128,1.99143\n1.42472,1.99140\n1.42817,1.99137\n1.43162,1.99134\n1.43508,1.99131\n1.43853,1.99128\n1.44198,1.99125\n1.44543,1.99122\n1.44888,1.99119\n1.45233,1.99116\n1.45579,1.99113\n1.45924,1.99110\n1.46270,1.99107\n1.46615,1.99104\n1.46960,1.99101\n1.47306,1.99098\n1.47652,1.99095\n1.47997,1.99093\n1.48343,1.99090\n1.48689,1.99087\n1.49034,1.99084\n1.49380,1.99082\n1.49726,1.99079\n1.50072,1.99076\n1.50418,1.99073\n1.50764,1.99071\n1.51110,1.99068\n1.51456,1.99066\n1.51802,1.99063\n1.52148,1.99060\n1.52494,1.99058\n1.52841,1.99055\n1.53187,1.99053\n1.53533,1.99050\n1.53880,1.99048\n1.54226,1.99045\n1.54573,1.99043\n1.54919,1.99040\n1.55266,1.99038\n1.55612,1.99035\n1.55959,1.99033\n1.56306,1.99031\n1.56652,1.99028\n1.56999,1.99026\n1.57346,1.99024\n1.57693,1.99021\n1.58040,1.99019\n1.58387,1.99017\n1.58734,1.99014\n1.59081,1.99012\n1.59428,1.99010\n1.59775,1.99008\n1.60122,1.99005\n1.60469,1.99003\n1.60817,1.99001\n1.61164,1.98999\n1.61511,1.98997\n1.61859,1.98994\n1.62206,1.98992\n1.62554,1.98990\n1.62901,1.98988\n1.63249,1.98986\n1.63596,1.98984\n1.63944,1.98982\n1.64292,1.98980\n1.64640,1.98978\n1.64987,1.98976\n1.65335,1.98974\n1.65683,1.98972\n1.66031,1.98970\n1.66379,1.98968\n1.66727,1.98966\n1.67075,1.98964\n1.67423,1.98962\n1.67771,1.98960\n1.68120,1.98958\n1.68468,1.98956\n1.68816,1.98954\n\nwl,k\n0.21140,1.59962E-01\n0.21298,1.50938E-01\n0.21456,1.42345E-01\n0.21614,1.34161E-01\n0.21772,1.26366E-01\n0.21930,1.18942E-01\n0.22089,1.11870E-01\n0.22247,1.05135E-01\n0.22405,9.87212E-02\n0.22563,9.26139E-02\n0.22721,8.67992E-02\n0.22880,8.12643E-02\n0.23038,7.59968E-02\n0.23196,7.09853E-02\n0.23354,6.62188E-02\n0.23513,6.16872E-02\n0.23671,5.73806E-02\n0.23829,5.32900E-02\n0.23987,4.94066E-02\n0.24146,4.57222E-02\n0.24304,4.22290E-02\n0.24462,3.89197E-02\n0.24621,3.57874E-02\n0.24779,3.28252E-02\n0.24937,3.00270E-02\n0.25096,2.73867E-02\n0.25254,2.48991E-02\n0.25412,2.25581E-02\n0.25571,2.03592E-02\n0.25729,1.82973E-02\n0.25887,1.63677E-02\n0.26046,1.45661E-02\n0.26204,1.28880E-02\n0.26363,1.13298E-02\n0.26521,9.88740E-03\n0.26680,8.55734E-03\n0.26838,7.33580E-03\n0.26996,6.21973E-03\n0.27155,5.20602E-03\n0.27313,4.29126E-03\n0.27472,3.47269E-03\n0.27630,2.74744E-03\n0.27789,2.11310E-03\n0.27947,1.56670E-03\n0.28106,1.10595E-03\n0.28264,7.28479E-04\n0.28423,4.31887E-04\n0.28581,2.14183E-04\n0.28740,7.28827E-05\n0.28898,6.14076E-06\n0.29057,0.00000E+00\n0.29215,0.00000E+00\n0.29374,0.00000E+00\n0.29533,0.00000E+00\n0.29691,0.00000E+00\n0.29850,0.00000E+00\n0.30008,0.00000E+00\n0.30167,0.00000E+00\n0.30325,0.00000E+00\n0.30484,0.00000E+00\n0.30643,0.00000E+00\n0.30801,0.00000E+00\n0.30960,0.00000E+00\n0.31119,0.00000E+00\n0.31277,0.00000E+00\n0.31436,0.00000E+00\n0.31595,0.00000E+00\n0.31753,0.00000E+00\n0.31912,0.00000E+00\n0.32070,0.00000E+00\n0.32229,0.00000E+00\n0.32388,0.00000E+00\n0.32547,0.00000E+00\n0.32705,0.00000E+00\n0.32864,0.00000E+00\n0.33023,0.00000E+00\n0.33181,0.00000E+00\n0.33340,0.00000E+00\n0.33499,0.00000E+00\n0.33658,0.00000E+00\n0.33816,0.00000E+00\n0.33975,0.00000E+00\n0.34134,0.00000E+00\n0.34292,0.00000E+00\n0.34451,0.00000E+00\n0.34610,0.00000E+00\n0.34769,0.00000E+00\n0.34928,0.00000E+00\n0.35086,0.00000E+00\n0.35245,0.00000E+00\n0.35404,0.00000E+00\n0.35563,0.00000E+00\n0.35721,0.00000E+00\n0.35880,0.00000E+00\n0.36039,0.00000E+00\n0.36198,0.00000E+00\n0.36357,0.00000E+00\n0.36515,0.00000E+00\n0.36674,0.00000E+00\n0.36833,0.00000E+00\n0.36992,0.00000E+00\n0.37151,0.00000E+00\n0.37310,0.00000E+00\n0.37468,0.00000E+00\n0.37627,0.00000E+00\n0.37786,0.00000E+00\n0.37945,0.00000E+00\n0.38104,0.00000E+00\n0.38263,0.00000E+00\n0.38422,0.00000E+00\n0.38581,0.00000E+00\n0.38739,0.00000E+00\n0.38898,0.00000E+00\n0.39057,0.00000E+00\n0.39216,0.00000E+00\n0.39375,0.00000E+00\n0.39534,0.00000E+00\n0.39693,0.00000E+00\n0.39852,0.00000E+00\n0.40011,0.00000E+00\n0.40169,0.00000E+00\n0.40328,0.00000E+00\n0.40487,0.00000E+00\n0.40646,0.00000E+00\n0.40805,0.00000E+00\n0.40964,0.00000E+00\n0.41123,0.00000E+00\n0.41282,0.00000E+00\n0.41441,0.00000E+00\n0.41600,0.00000E+00\n0.41759,0.00000E+00\n0.41918,0.00000E+00\n0.42077,0.00000E+00\n0.42235,0.00000E+00\n0.42394,0.00000E+00\n0.42553,0.00000E+00\n0.42712,0.00000E+00\n0.42871,0.00000E+00\n0.43030,0.00000E+00\n0.43189,0.00000E+00\n0.43348,0.00000E+00\n0.43507,0.00000E+00\n0.43666,0.00000E+00\n0.43825,0.00000E+00\n0.43984,0.00000E+00\n0.44143,0.00000E+00\n0.44302,0.00000E+00\n0.44461,0.00000E+00\n0.44620,0.00000E+00\n0.44779,0.00000E+00\n0.44938,0.00000E+00\n0.45097,0.00000E+00\n0.45256,0.00000E+00\n0.45415,0.00000E+00\n0.45574,0.00000E+00\n0.45733,0.00000E+00\n0.45892,0.00000E+00\n0.46051,0.00000E+00\n0.46210,0.00000E+00\n0.46369,0.00000E+00\n0.46528,0.00000E+00\n0.46687,0.00000E+00\n0.46846,0.00000E+00\n0.47005,0.00000E+00\n0.47164,0.00000E+00\n0.47323,0.00000E+00\n0.47482,0.00000E+00\n0.47641,0.00000E+00\n0.47800,0.00000E+00\n0.47959,0.00000E+00\n0.48118,0.00000E+00\n0.48277,0.00000E+00\n0.48436,0.00000E+00\n0.48595,0.00000E+00\n0.48754,0.00000E+00\n0.48913,0.00000E+00\n0.49072,0.00000E+00\n0.49231,0.00000E+00\n0.49390,0.00000E+00\n0.49549,0.00000E+00\n0.49708,0.00000E+00\n0.49867,0.00000E+00\n0.50026,0.00000E+00\n0.50185,0.00000E+00\n0.50344,0.00000E+00\n0.50503,0.00000E+00\n0.50662,0.00000E+00\n0.50821,0.00000E+00\n0.50980,0.00000E+00\n0.51139,0.00000E+00\n0.51298,0.00000E+00\n0.51457,0.00000E+00\n0.51616,0.00000E+00\n0.51775,0.00000E+00\n0.51934,0.00000E+00\n0.52093,0.00000E+00\n0.52252,0.00000E+00\n0.52411,0.00000E+00\n0.52569,0.00000E+00\n0.52728,0.00000E+00\n0.52887,0.00000E+00\n0.53046,0.00000E+00\n0.53205,0.00000E+00\n0.53364,0.00000E+00\n0.53523,0.00000E+00\n0.53682,0.00000E+00\n0.53841,0.00000E+00\n0.54000,0.00000E+00\n0.54159,0.00000E+00\n0.54318,0.00000E+00\n0.54477,0.00000E+00\n0.54636,0.00000E+00\n0.54795,0.00000E+00\n0.54954,0.00000E+00\n0.55113,0.00000E+00\n0.55272,0.00000E+00\n0.55431,0.00000E+00\n0.55590,0.00000E+00\n0.55749,0.00000E+00\n0.55908,0.00000E+00\n0.56067,0.00000E+00\n0.56226,0.00000E+00\n0.56385,0.00000E+00\n0.56544,0.00000E+00\n0.56703,0.00000E+00\n0.56861,0.00000E+00\n0.57020,0.00000E+00\n0.57179,0.00000E+00\n0.57338,0.00000E+00\n0.57497,0.00000E+00\n0.57656,0.00000E+00\n0.57815,0.00000E+00\n0.57974,0.00000E+00\n0.58133,0.00000E+00\n0.58292,0.00000E+00\n0.58451,0.00000E+00\n0.58610,0.00000E+00\n0.58768,0.00000E+00\n0.58927,0.00000E+00\n0.59086,0.00000E+00\n0.59245,0.00000E+00\n0.59404,0.00000E+00\n0.59563,0.00000E+00\n0.59722,0.00000E+00\n0.59881,0.00000E+00\n0.60039,0.00000E+00\n0.60198,0.00000E+00\n0.60357,0.00000E+00\n0.60516,0.00000E+00\n0.60675,0.00000E+00\n0.60834,0.00000E+00\n0.60993,0.00000E+00\n0.61151,0.00000E+00\n0.61310,0.00000E+00\n0.61469,0.00000E+00\n0.61628,0.00000E+00\n0.61787,0.00000E+00\n0.61946,0.00000E+00\n0.62104,0.00000E+00\n0.62263,0.00000E+00\n0.62422,0.00000E+00\n0.62581,0.00000E+00\n0.62740,0.00000E+00\n0.62898,0.00000E+00\n0.63057,0.00000E+00\n0.63216,0.00000E+00\n0.63375,0.00000E+00\n0.63533,0.00000E+00\n0.63692,0.00000E+00\n0.63851,0.00000E+00\n0.64010,0.00000E+00\n0.64168,0.00000E+00\n0.64327,0.00000E+00\n0.64486,0.00000E+00\n0.64645,0.00000E+00\n0.64803,0.00000E+00\n0.64962,0.00000E+00\n0.65121,0.00000E+00\n0.65280,0.00000E+00\n0.65438,0.00000E+00\n0.65597,0.00000E+00\n0.65756,0.00000E+00\n0.65914,0.00000E+00\n0.66073,0.00000E+00\n0.66232,0.00000E+00\n0.66390,0.00000E+00\n0.66549,0.00000E+00\n0.66708,0.00000E+00\n0.66866,0.00000E+00\n0.67025,0.00000E+00\n0.67184,0.00000E+00\n0.67342,0.00000E+00\n0.67501,0.00000E+00\n0.67659,0.00000E+00\n0.67818,0.00000E+00\n0.67977,0.00000E+00\n0.68135,0.00000E+00\n0.68294,0.00000E+00\n0.68452,0.00000E+00\n0.68611,0.00000E+00\n0.68770,0.00000E+00\n0.68928,0.00000E+00\n0.69087,0.00000E+00\n0.69245,0.00000E+00\n0.69404,0.00000E+00\n0.69562,0.00000E+00\n0.69721,0.00000E+00\n0.69879,0.00000E+00\n0.70038,0.00000E+00\n0.70196,0.00000E+00\n0.70355,0.00000E+00\n0.70513,0.00000E+00\n0.70672,0.00000E+00\n0.70830,0.00000E+00\n0.70989,0.00000E+00\n0.71147,0.00000E+00\n0.71306,0.00000E+00\n0.71464,0.00000E+00\n0.71623,0.00000E+00\n0.71781,0.00000E+00\n0.71940,0.00000E+00\n0.72098,0.00000E+00\n0.72256,0.00000E+00\n0.72415,0.00000E+00\n0.72573,0.00000E+00\n0.72732,0.00000E+00\n0.72890,0.00000E+00\n0.73048,0.00000E+00\n0.73207,0.00000E+00\n0.73365,0.00000E+00\n0.73523,0.00000E+00\n0.73682,0.00000E+00\n0.73840,0.00000E+00\n0.73998,0.00000E+00\n0.74157,0.00000E+00\n0.74315,0.00000E+00\n0.74473,0.00000E+00\n0.74631,0.00000E+00\n0.74790,0.00000E+00\n0.74948,0.00000E+00\n0.75106,0.00000E+00\n0.75264,0.00000E+00\n0.75423,0.00000E+00\n0.75581,0.00000E+00\n0.75739,0.00000E+00\n0.75897,0.00000E+00\n0.76056,0.00000E+00\n0.76214,0.00000E+00\n0.76372,0.00000E+00\n0.76530,0.00000E+00\n0.76688,0.00000E+00\n0.76846,0.00000E+00\n0.77004,0.00000E+00\n0.77163,0.00000E+00\n0.77321,0.00000E+00\n0.77479,0.00000E+00\n0.77637,0.00000E+00\n0.77795,0.00000E+00\n0.77953,0.00000E+00\n0.78111,0.00000E+00\n0.78269,0.00000E+00\n0.78427,0.00000E+00\n0.78585,0.00000E+00\n0.78743,0.00000E+00\n0.78901,0.00000E+00\n0.79059,0.00000E+00\n0.79217,0.00000E+00\n0.79375,0.00000E+00\n0.79533,0.00000E+00\n0.79691,0.00000E+00\n0.79849,0.00000E+00\n0.80007,0.00000E+00\n0.80165,0.00000E+00\n0.80323,0.00000E+00\n0.80481,0.00000E+00\n0.80639,0.00000E+00\n0.80797,0.00000E+00\n0.80955,0.00000E+00\n0.81113,0.00000E+00\n0.81270,0.00000E+00\n0.81428,0.00000E+00\n0.81586,0.00000E+00\n0.81744,0.00000E+00\n0.81902,0.00000E+00\n0.82059,0.00000E+00\n0.82217,0.00000E+00\n0.82375,0.00000E+00\n0.82533,0.00000E+00\n0.82691,0.00000E+00\n0.82848,0.00000E+00\n0.83006,0.00000E+00\n0.83164,0.00000E+00\n0.83321,0.00000E+00\n0.83479,0.00000E+00\n0.83637,0.00000E+00\n0.83794,0.00000E+00\n0.83952,0.00000E+00\n0.84110,0.00000E+00\n0.84267,0.00000E+00\n0.84425,0.00000E+00\n0.84583,0.00000E+00\n0.84740,0.00000E+00\n0.84898,0.00000E+00\n0.85055,0.00000E+00\n0.85213,0.00000E+00\n0.85370,0.00000E+00\n0.85528,0.00000E+00\n0.85686,0.00000E+00\n0.85843,0.00000E+00\n0.86001,0.00000E+00\n0.86158,0.00000E+00\n0.86315,0.00000E+00\n0.86473,0.00000E+00\n0.86630,0.00000E+00\n0.86788,0.00000E+00\n0.86945,0.00000E+00\n0.87103,0.00000E+00\n0.87260,0.00000E+00\n0.87417,0.00000E+00\n0.87575,0.00000E+00\n0.87732,0.00000E+00\n0.87889,0.00000E+00\n0.88047,0.00000E+00\n0.88204,0.00000E+00\n0.88361,0.00000E+00\n0.88519,0.00000E+00\n0.88676,0.00000E+00\n0.88833,0.00000E+00\n0.88990,0.00000E+00\n0.89148,0.00000E+00\n0.89305,0.00000E+00\n0.89462,0.00000E+00\n0.89619,0.00000E+00\n0.89776,0.00000E+00\n0.89934,0.00000E+00\n0.90091,0.00000E+00\n0.90248,0.00000E+00\n0.90405,0.00000E+00\n0.90562,0.00000E+00\n0.90719,0.00000E+00\n0.90876,0.00000E+00\n0.91033,0.00000E+00\n0.91190,0.00000E+00\n0.91347,0.00000E+00\n0.91504,0.00000E+00\n0.91661,0.00000E+00\n0.91818,0.00000E+00\n0.91975,0.00000E+00\n0.92132,0.00000E+00\n0.92289,0.00000E+00\n0.92446,0.00000E+00\n0.92603,0.00000E+00\n0.92760,0.00000E+00\n0.92917,0.00000E+00\n0.93074,0.00000E+00\n0.93230,0.00000E+00\n0.93387,0.00000E+00\n0.93544,0.00000E+00\n0.93701,0.00000E+00\n0.93858,0.00000E+00\n0.94014,0.00000E+00\n0.94171,0.00000E+00\n0.94328,0.00000E+00\n0.94485,0.00000E+00\n0.94641,0.00000E+00\n0.94798,0.00000E+00\n0.94955,0.00000E+00\n0.95111,0.00000E+00\n0.95268,0.00000E+00\n0.95425,0.00000E+00\n0.95581,0.00000E+00\n0.95738,0.00000E+00\n0.95894,0.00000E+00\n0.96051,0.00000E+00\n0.96207,0.00000E+00\n0.96364,0.00000E+00\n0.96520,0.00000E+00\n0.96677,0.00000E+00\n0.96833,0.00000E+00\n0.96990,0.00000E+00\n0.97146,0.00000E+00\n0.97303,0.00000E+00\n0.97459,0.00000E+00\n0.97616,0.00000E+00\n0.97772,0.00000E+00\n0.97928,0.00000E+00\n0.98085,0.00000E+00\n0.98241,0.00000E+00\n0.98397,0.00000E+00\n0.98554,0.00000E+00\n0.98710,0.00000E+00\n0.98866,0.00000E+00\n0.99022,0.00000E+00\n0.99179,0.00000E+00\n0.99335,0.00000E+00\n0.99491,0.00000E+00\n0.99647,0.00000E+00\n0.99803,0.00000E+00\n0.99959,0.00000E+00\n1.01061,0.00000E+00\n1.01400,0.00000E+00\n1.01740,0.00000E+00\n1.02080,0.00000E+00\n1.02419,0.00000E+00\n1.02759,0.00000E+00\n1.03099,0.00000E+00\n1.03439,0.00000E+00\n1.03778,0.00000E+00\n1.04118,0.00000E+00\n1.04458,0.00000E+00\n1.04798,0.00000E+00\n1.05138,0.00000E+00\n1.05479,0.00000E+00\n1.05819,0.00000E+00\n1.06159,0.00000E+00\n1.06499,0.00000E+00\n1.06839,0.00000E+00\n1.07180,0.00000E+00\n1.07520,0.00000E+00\n1.07860,0.00000E+00\n1.08201,0.00000E+00\n1.08541,0.00000E+00\n1.08882,0.00000E+00\n1.09223,0.00000E+00\n1.09563,0.00000E+00\n1.09904,0.00000E+00\n1.10245,0.00000E+00\n1.10585,0.00000E+00\n1.10926,0.00000E+00\n1.11267,0.00000E+00\n1.11608,0.00000E+00\n1.11949,0.00000E+00\n1.12290,0.00000E+00\n1.12631,0.00000E+00\n1.12972,0.00000E+00\n1.13313,0.00000E+00\n1.13654,0.00000E+00\n1.13996,0.00000E+00\n1.14337,0.00000E+00\n1.14678,0.00000E+00\n1.15020,0.00000E+00\n1.15361,0.00000E+00\n1.15702,0.00000E+00\n1.16044,0.00000E+00\n1.16385,0.00000E+00\n1.16727,0.00000E+00\n1.17069,0.00000E+00\n1.17410,0.00000E+00\n1.17752,0.00000E+00\n1.18094,0.00000E+00\n1.18436,0.00000E+00\n1.18777,0.00000E+00\n1.19119,0.00000E+00\n1.19461,0.00000E+00\n1.19803,0.00000E+00\n1.20145,0.00000E+00\n1.20487,0.00000E+00\n1.20829,0.00000E+00\n1.21172,0.00000E+00\n1.21514,0.00000E+00\n1.21856,0.00000E+00\n1.22198,0.00000E+00\n1.22541,0.00000E+00\n1.22883,0.00000E+00\n1.23225,0.00000E+00\n1.23568,0.00000E+00\n1.23910,0.00000E+00\n1.24253,0.00000E+00\n1.24596,0.00000E+00\n1.24938,0.00000E+00\n1.25281,0.00000E+00\n1.25624,0.00000E+00\n1.25966,0.00000E+00\n1.26309,0.00000E+00\n1.26652,0.00000E+00\n1.26995,0.00000E+00\n1.27338,0.00000E+00\n1.27681,0.00000E+00\n1.28024,0.00000E+00\n1.28367,0.00000E+00\n1.28710,0.00000E+00\n1.29054,0.00000E+00\n1.29397,0.00000E+00\n1.29740,0.00000E+00\n1.30083,0.00000E+00\n1.30427,0.00000E+00\n1.30770,0.00000E+00\n1.31114,0.00000E+00\n1.31457,0.00000E+00\n1.31801,0.00000E+00\n1.32144,0.00000E+00\n1.32488,0.00000E+00\n1.32832,0.00000E+00\n1.33175,0.00000E+00\n1.33519,0.00000E+00\n1.33863,0.00000E+00\n1.34207,0.00000E+00\n1.34551,0.00000E+00\n1.34895,0.00000E+00\n1.35239,0.00000E+00\n1.35583,0.00000E+00\n1.35927,0.00000E+00\n1.36271,0.00000E+00\n1.36615,0.00000E+00\n1.36959,0.00000E+00\n1.37303,0.00000E+00\n1.37648,0.00000E+00\n1.37992,0.00000E+00\n1.38336,0.00000E+00\n1.38681,0.00000E+00\n1.39025,0.00000E+00\n1.39370,0.00000E+00\n1.39714,0.00000E+00\n1.40059,0.00000E+00\n1.40404,0.00000E+00\n1.40748,0.00000E+00\n1.41093,0.00000E+00\n1.41438,0.00000E+00\n1.41783,0.00000E+00\n1.42128,0.00000E+00\n1.42472,0.00000E+00\n1.42817,0.00000E+00\n1.43162,0.00000E+00\n1.43508,0.00000E+00\n1.43853,0.00000E+00\n1.44198,0.00000E+00\n1.44543,0.00000E+00\n1.44888,0.00000E+00\n1.45233,0.00000E+00\n1.45579,0.00000E+00\n1.45924,0.00000E+00\n1.46270,0.00000E+00\n1.46615,0.00000E+00\n1.46960,0.00000E+00\n1.47306,0.00000E+00\n1.47652,0.00000E+00\n1.47997,0.00000E+00\n1.48343,0.00000E+00\n1.48689,0.00000E+00\n1.49034,0.00000E+00\n1.49380,0.00000E+00\n1.49726,0.00000E+00\n1.50072,0.00000E+00\n1.50418,0.00000E+00\n1.50764,0.00000E+00\n1.51110,0.00000E+00\n1.51456,0.00000E+00\n1.51802,0.00000E+00\n1.52148,0.00000E+00\n1.52494,0.00000E+00\n1.52841,0.00000E+00\n1.53187,0.00000E+00\n1.53533,0.00000E+00\n1.53880,0.00000E+00\n1.54226,0.00000E+00\n1.54573,0.00000E+00\n1.54919,0.00000E+00\n1.55266,0.00000E+00\n1.55612,0.00000E+00\n1.55959,0.00000E+00\n1.56306,0.00000E+00\n1.56652,0.00000E+00\n1.56999,0.00000E+00\n1.57346,0.00000E+00\n1.57693,0.00000E+00\n1.58040,0.00000E+00\n1.58387,0.00000E+00\n1.58734,0.00000E+00\n1.59081,0.00000E+00\n1.59428,0.00000E+00\n1.59775,0.00000E+00\n1.60122,0.00000E+00\n1.60469,0.00000E+00\n1.60817,0.00000E+00\n1.61164,0.00000E+00\n1.61511,0.00000E+00\n1.61859,0.00000E+00\n1.62206,0.00000E+00\n1.62554,0.00000E+00\n1.62901,0.00000E+00\n1.63249,0.00000E+00\n1.63596,0.00000E+00\n1.63944,0.00000E+00\n1.64292,0.00000E+00\n1.64640,0.00000E+00\n1.64987,0.00000E+00\n1.65335,0.00000E+00\n1.65683,0.00000E+00\n1.66031,0.00000E+00\n1.66379,0.00000E+00\n1.66727,0.00000E+00\n1.67075,0.00000E+00\n1.67423,0.00000E+00\n1.67771,0.00000E+00\n1.68120,0.00000E+00\n1.68468,0.00000E+00\n1.68816,0.00000E+00\n',
    # SiO2
    'n_SiO2_wvl0p21-6p7um_Malitson1965.csv': 'wl,n\n0.2100,1.5383576204905\n0.2174,1.530846431063\n0.2251,1.5240789072975\n0.2330,1.5180417677275\n0.2412,1.5125721155558\n0.2497,1.5076095872199\n0.2585,1.5031009629039\n0.2676,1.498999218542\n0.2770,1.495262719426\n0.2868,1.4918215034661\n0.2969,1.488683281387\n0.3074,1.4857914366574\n0.3182,1.4831504333467\n0.3294,1.4807144415912\n0.3410,1.4784676522483\n0.3530,1.4763951298847\n0.3655,1.4744682820342\n0.3783,1.4727046797948\n0.3917,1.4710525123802\n0.4055,1.4695286500209\n0.4197,1.4681218218832\n0.4345,1.4668048202486\n0.4498,1.465580829975\n0.4657,1.4644360310913\n0.4821,1.4633719346282\n0.4991,1.4623764385944\n0.5167,1.4614449911601\n0.5349,1.4605730794883\n0.5537,1.4597562854765\n0.5732,1.4589865613939\n0.5934,1.4582607881284\n0.6143,1.4575758068817\n0.6360,1.4569256013294\n0.6584,1.4563104080175\n0.6816,1.4557246986958\n0.7056,1.4551660299221\n0.7305,1.4546298754538\n0.7562,1.4541161650842\n0.7829,1.4536188536247\n0.8104,1.4531396102638\n0.8390,1.4526712743322\n0.8686,1.4522138205731\n0.8992,1.4517653834747\n0.9308,1.4513240787777\n0.9636,1.4508853971281\n0.9976,1.450447735732\n1.033,1.4500069615101\n1.069,1.4495710901504\n1.107,1.4491214616538\n1.146,1.448668310738\n1.186,1.4482096590065\n1.228,1.4477322458328\n1.271,1.4472455774929\n1.316,1.4467363524093\n1.362,1.4462138519129\n1.410,1.445664578157\n1.460,1.4450861470109\n1.512,1.4444759883488\n1.565,1.4438434020915\n1.620,1.4431739285381\n1.677,1.4424645759259\n1.736,1.4417121733672\n1.797,1.4409133669095\n1.861,1.4400509385522\n1.926,1.43914806608\n1.994,1.4381729429417\n2.064,1.4371349603433\n2.137,1.4360139618555\n2.212,1.4348196176837\n2.290,1.433529881253\n2.371,1.4321372109342\n2.454,1.4306516985468\n2.541,1.4290287283802\n2.630,1.427296093753\n2.723,1.4254044329951\n2.819,1.4233613684394\n2.918,1.4211544161909\n3.021,1.4187459519934\n3.128,1.416117293379\n3.238,1.4132741569442\n3.352,1.4101696832452\n3.470,1.4067782146466\n3.592,1.4030708962299\n3.719,1.3989819997456\n3.850,1.3945035722002\n3.986,1.3895553417944\n4.126,1.3841208059058\n4.271,1.3780997735118\n4.422,1.3713701305288\n4.578,1.36388143366\n4.739,1.3555262189157\n4.906,1.3461171232165\n5.079,1.3354823573874\n5.258,1.3234105439689\n5.443,1.3096384003386\n5.635,1.2937460280032\n5.833,1.2753723963511\n6.039,1.2537289561387\n6.252,1.2280888354422\n6.472,1.1973256716307\n6.700,1.1596494139777\n',
    # Ta2O5
    'n_Ta2O5_wvl0p35-1p80um_Gao2012.csv': 'wl,n\n0.350,2.317048\n0.352,2.313395\n0.354,2.309832\n0.356,2.306355\n0.358,2.302962\n0.360,2.299649\n0.362,2.296414\n0.364,2.293255\n0.366,2.290169\n0.368,2.287153\n0.370,2.284205\n0.372,2.281324\n0.374,2.278507\n0.376,2.275751\n0.378,2.273056\n0.380,2.270419\n0.382,2.267838\n0.384,2.265313\n0.386,2.262840\n0.388,2.260419\n0.390,2.258048\n0.392,2.255726\n0.394,2.253451\n0.396,2.251222\n0.398,2.249037\n0.400,2.246896\n0.402,2.244797\n0.404,2.242739\n0.406,2.240720\n0.408,2.238741\n0.410,2.236799\n0.412,2.234894\n0.414,2.233025\n0.416,2.231190\n0.418,2.229390\n0.420,2.227622\n0.422,2.225887\n0.424,2.224183\n0.426,2.222510\n0.428,2.220867\n0.430,2.219252\n0.432,2.217666\n0.434,2.216108\n0.436,2.214577\n0.438,2.213072\n0.440,2.211593\n0.442,2.210139\n0.444,2.208709\n0.446,2.207304\n0.448,2.205921\n0.450,2.204562\n0.452,2.203225\n0.454,2.201910\n0.456,2.200616\n0.458,2.199343\n0.460,2.198091\n0.462,2.196858\n0.464,2.195645\n0.466,2.194451\n0.468,2.193275\n0.470,2.192118\n0.472,2.190979\n0.474,2.189857\n0.476,2.188752\n0.478,2.187664\n0.480,2.186592\n0.482,2.185537\n0.484,2.184497\n0.486,2.183473\n0.488,2.182463\n0.490,2.181469\n0.492,2.180489\n0.494,2.179523\n0.496,2.178571\n0.498,2.177633\n0.500,2.176708\n0.502,2.175796\n0.504,2.174897\n0.506,2.174010\n0.508,2.173136\n0.510,2.172274\n0.512,2.171424\n0.514,2.170586\n0.516,2.169759\n0.518,2.168943\n0.520,2.168138\n0.522,2.167345\n0.524,2.166561\n0.526,2.165788\n0.528,2.165026\n0.530,2.164273\n0.532,2.163530\n0.534,2.162797\n0.536,2.162074\n0.538,2.161360\n0.540,2.160655\n0.542,2.159959\n0.544,2.159272\n0.546,2.158593\n0.548,2.157923\n0.550,2.157262\n0.552,2.156609\n0.554,2.155964\n0.556,2.155327\n0.558,2.154697\n0.560,2.154076\n0.562,2.153462\n0.564,2.152856\n0.566,2.152256\n0.568,2.151665\n0.570,2.151080\n0.572,2.150502\n0.574,2.149931\n0.576,2.149367\n0.578,2.148809\n0.580,2.148258\n0.582,2.147714\n0.584,2.147175\n0.586,2.146643\n0.588,2.146118\n0.590,2.145598\n0.592,2.145084\n0.594,2.144576\n0.596,2.144074\n0.598,2.143577\n0.600,2.143086\n0.602,2.142601\n0.604,2.142121\n0.606,2.141646\n0.608,2.141177\n0.610,2.140712\n0.612,2.140253\n0.614,2.139799\n0.616,2.139350\n0.618,2.138906\n0.620,2.138466\n0.622,2.138032\n0.624,2.137602\n0.626,2.137176\n0.628,2.136755\n0.630,2.136339\n0.632,2.135927\n0.634,2.135520\n0.636,2.135116\n0.638,2.134717\n0.640,2.134322\n0.642,2.133931\n0.644,2.133545\n0.646,2.133162\n0.648,2.132783\n0.650,2.132408\n0.652,2.132037\n0.654,2.131669\n0.656,2.131306\n0.658,2.130946\n0.660,2.130589\n0.662,2.130236\n0.664,2.129887\n0.666,2.129541\n0.668,2.129199\n0.670,2.128860\n0.672,2.128524\n0.674,2.128191\n0.676,2.127862\n0.678,2.127536\n0.680,2.127213\n0.682,2.126893\n0.684,2.126577\n0.686,2.126263\n0.688,2.125952\n0.690,2.125645\n0.692,2.125340\n0.694,2.125038\n0.696,2.124739\n0.698,2.124443\n0.700,2.124149\n0.702,2.123858\n0.704,2.123570\n0.706,2.123285\n0.708,2.123002\n0.710,2.122722\n0.712,2.122444\n0.714,2.122169\n0.716,2.121897\n0.718,2.121626\n0.720,2.121359\n0.722,2.121093\n0.724,2.120831\n0.726,2.120570\n0.728,2.120312\n0.730,2.120056\n0.732,2.119802\n0.734,2.119551\n0.736,2.119302\n0.738,2.119055\n0.740,2.118810\n0.742,2.118567\n0.744,2.118327\n0.746,2.118088\n0.748,2.117852\n0.750,2.117617\n0.752,2.117385\n0.754,2.117155\n0.756,2.116926\n0.758,2.116700\n0.760,2.116475\n0.762,2.116253\n0.764,2.116032\n0.766,2.115813\n0.768,2.115596\n0.770,2.115381\n0.772,2.115167\n0.774,2.114955\n0.776,2.114746\n0.778,2.114537\n0.780,2.114331\n0.782,2.114126\n0.784,2.113923\n0.786,2.113722\n0.788,2.113522\n0.790,2.113324\n0.792,2.113127\n0.794,2.112932\n0.796,2.112739\n0.798,2.112547\n0.800,2.112356\n0.802,2.112168\n0.804,2.111980\n0.806,2.111794\n0.808,2.111610\n0.810,2.111427\n0.812,2.111246\n0.814,2.111066\n0.816,2.110887\n0.818,2.110710\n0.820,2.110534\n0.822,2.110359\n0.824,2.110186\n0.826,2.110015\n0.828,2.109844\n0.830,2.109675\n0.832,2.109507\n0.834,2.109340\n0.836,2.109175\n0.838,2.109011\n0.840,2.108848\n0.842,2.108687\n0.844,2.108526\n0.846,2.108367\n0.848,2.108209\n0.850,2.108052\n0.852,2.107897\n0.854,2.107742\n0.856,2.107589\n0.858,2.107437\n0.860,2.107286\n0.862,2.107136\n0.864,2.106987\n0.866,2.106839\n0.868,2.106692\n0.870,2.106547\n0.872,2.106402\n0.874,2.106259\n0.876,2.106116\n0.878,2.105975\n0.880,2.105834\n0.882,2.105695\n0.884,2.105557\n0.886,2.105419\n0.888,2.105283\n0.890,2.105147\n0.892,2.105013\n0.894,2.104879\n0.896,2.104747\n0.898,2.104615\n0.900,2.104484\n0.902,2.104354\n0.904,2.104225\n0.906,2.104097\n0.908,2.103970\n0.910,2.103844\n0.912,2.103718\n0.914,2.103594\n0.916,2.103470\n0.918,2.103347\n0.920,2.103225\n0.922,2.103104\n0.924,2.102984\n0.926,2.102864\n0.928,2.102746\n0.930,2.102628\n0.932,2.102511\n0.934,2.102394\n0.936,2.102279\n0.938,2.102164\n0.940,2.102050\n0.942,2.101937\n0.944,2.101824\n0.946,2.101713\n0.948,2.101602\n0.950,2.101491\n0.952,2.101382\n0.954,2.101273\n0.956,2.101165\n0.958,2.101057\n0.960,2.100951\n0.962,2.100845\n0.964,2.100739\n0.966,2.100635\n0.968,2.100531\n0.970,2.100428\n0.972,2.100325\n0.974,2.100223\n0.976,2.100122\n0.978,2.100021\n0.980,2.099921\n0.982,2.099822\n0.984,2.099723\n0.986,2.099625\n0.988,2.099528\n0.990,2.099431\n0.992,2.099334\n0.994,2.099239\n0.996,2.099144\n0.998,2.099049\n1.000,2.098955\n1.002,2.098862\n1.004,2.098769\n1.006,2.098677\n1.008,2.098586\n1.010,2.098495\n1.012,2.098404\n1.014,2.098315\n1.016,2.098225\n1.018,2.098136\n1.020,2.098048\n1.022,2.097961\n1.024,2.097873\n1.026,2.097787\n1.028,2.097701\n1.030,2.097615\n1.032,2.097530\n1.034,2.097446\n1.036,2.097362\n1.038,2.097278\n1.040,2.097195\n1.042,2.097112\n1.044,2.097030\n1.046,2.096949\n1.048,2.096868\n1.050,2.096787\n1.052,2.096707\n1.054,2.096627\n1.056,2.096548\n1.058,2.096470\n1.060,2.096391\n1.062,2.096314\n1.064,2.096236\n1.066,2.096159\n1.068,2.096083\n1.070,2.096007\n1.072,2.095931\n1.074,2.095856\n1.076,2.095782\n1.078,2.095707\n1.080,2.095634\n1.082,2.095560\n1.084,2.095487\n1.086,2.095415\n1.088,2.095343\n1.090,2.095271\n1.092,2.095200\n1.094,2.095129\n1.096,2.095058\n1.098,2.094988\n1.100,2.094918\n1.102,2.094849\n1.104,2.094780\n1.106,2.094712\n1.108,2.094643\n1.110,2.094576\n1.112,2.094508\n1.114,2.094441\n1.116,2.094375\n1.118,2.094308\n1.120,2.094242\n1.122,2.094177\n1.124,2.094112\n1.126,2.094047\n1.128,2.093982\n1.130,2.093918\n1.132,2.093854\n1.134,2.093791\n1.136,2.093728\n1.138,2.093665\n1.140,2.093603\n1.142,2.093541\n1.144,2.093479\n1.146,2.093418\n1.148,2.093356\n1.150,2.093296\n1.152,2.093235\n1.154,2.093175\n1.156,2.093116\n1.158,2.093056\n1.160,2.092997\n1.162,2.092938\n1.164,2.092880\n1.166,2.092821\n1.168,2.092764\n1.170,2.092706\n1.172,2.092649\n1.174,2.092592\n1.176,2.092535\n1.178,2.092479\n1.180,2.092423\n1.182,2.092367\n1.184,2.092311\n1.186,2.092256\n1.188,2.092201\n1.190,2.092147\n1.192,2.092092\n1.194,2.092038\n1.196,2.091984\n1.198,2.091931\n1.200,2.091878\n1.202,2.091825\n1.204,2.091772\n1.206,2.091720\n1.208,2.091668\n1.210,2.091616\n1.212,2.091564\n1.214,2.091513\n1.216,2.091462\n1.218,2.091411\n1.220,2.091360\n1.222,2.091310\n1.224,2.091260\n1.226,2.091210\n1.228,2.091160\n1.230,2.091111\n1.232,2.091062\n1.234,2.091013\n1.236,2.090964\n1.238,2.090916\n1.240,2.090868\n1.242,2.090820\n1.244,2.090773\n1.246,2.090725\n1.248,2.090678\n1.250,2.090631\n1.252,2.090584\n1.254,2.090538\n1.256,2.090492\n1.258,2.090446\n1.260,2.090400\n1.262,2.090354\n1.264,2.090309\n1.266,2.090264\n1.268,2.090219\n1.270,2.090174\n1.272,2.090130\n1.274,2.090085\n1.276,2.090041\n1.278,2.089998\n1.280,2.089954\n1.282,2.089911\n1.284,2.089867\n1.286,2.089824\n1.288,2.089782\n1.290,2.089739\n1.292,2.089697\n1.294,2.089654\n1.296,2.089612\n1.298,2.089571\n1.300,2.089529\n1.302,2.089488\n1.304,2.089446\n1.306,2.089405\n1.308,2.089365\n1.310,2.089324\n1.312,2.089284\n1.314,2.089243\n1.316,2.089203\n1.318,2.089163\n1.320,2.089124\n1.322,2.089084\n1.324,2.089045\n1.326,2.089006\n1.328,2.088967\n1.330,2.088928\n1.332,2.088890\n1.334,2.088851\n1.336,2.088813\n1.338,2.088775\n1.340,2.088737\n1.342,2.088699\n1.344,2.088662\n1.346,2.088624\n1.348,2.088587\n1.350,2.088550\n1.352,2.088513\n1.354,2.088477\n1.356,2.088440\n1.358,2.088404\n1.360,2.088367\n1.362,2.088331\n1.364,2.088295\n1.366,2.088260\n1.368,2.088224\n1.370,2.088189\n1.372,2.088154\n1.374,2.088119\n1.376,2.088084\n1.378,2.088049\n1.380,2.088014\n1.382,2.087980\n1.384,2.087945\n1.386,2.087911\n1.388,2.087877\n1.390,2.087843\n1.392,2.087810\n1.394,2.087776\n1.396,2.087743\n1.398,2.087709\n1.400,2.087676\n1.402,2.087643\n1.404,2.087611\n1.406,2.087578\n1.408,2.087545\n1.410,2.087513\n1.412,2.087481\n1.414,2.087449\n1.416,2.087417\n1.418,2.087385\n1.420,2.087353\n1.422,2.087321\n1.424,2.087290\n1.426,2.087259\n1.428,2.087227\n1.430,2.087196\n1.432,2.087166\n1.434,2.087135\n1.436,2.087104\n1.438,2.087074\n1.440,2.087043\n1.442,2.087013\n1.444,2.086983\n1.446,2.086953\n1.448,2.086923\n1.450,2.086893\n1.452,2.086864\n1.454,2.086834\n1.456,2.086805\n1.458,2.086776\n1.460,2.086746\n1.462,2.086717\n1.464,2.086689\n1.466,2.086660\n1.468,2.086631\n1.470,2.086603\n1.472,2.086574\n1.474,2.086546\n1.476,2.086518\n1.478,2.086490\n1.480,2.086462\n1.482,2.086434\n1.484,2.086406\n1.486,2.086379\n1.488,2.086351\n1.490,2.086324\n1.492,2.086297\n1.494,2.086269\n1.496,2.086242\n1.498,2.086215\n1.500,2.086189\n1.502,2.086162\n1.504,2.086135\n1.506,2.086109\n1.508,2.086082\n1.510,2.086056\n1.512,2.086030\n1.514,2.086004\n1.516,2.085978\n1.518,2.085952\n1.520,2.085926\n1.522,2.085901\n1.524,2.085875\n1.526,2.085850\n1.528,2.085824\n1.530,2.085799\n1.532,2.085774\n1.534,2.085749\n1.536,2.085724\n1.538,2.085699\n1.540,2.085674\n1.542,2.085650\n1.544,2.085625\n1.546,2.085601\n1.548,2.085577\n1.550,2.085552\n1.552,2.085528\n1.554,2.085504\n1.556,2.085480\n1.558,2.085456\n1.560,2.085432\n1.562,2.085409\n1.564,2.085385\n1.566,2.085362\n1.568,2.085338\n1.570,2.085315\n1.572,2.085292\n1.574,2.085268\n1.576,2.085245\n1.578,2.085222\n1.580,2.085200\n1.582,2.085177\n1.584,2.085154\n1.586,2.085131\n1.588,2.085109\n1.590,2.085087\n1.592,2.085064\n1.594,2.085042\n1.596,2.085020\n1.598,2.084998\n1.600,2.084976\n1.602,2.084954\n1.604,2.084932\n1.606,2.084910\n1.608,2.084888\n1.610,2.084867\n1.612,2.084845\n1.614,2.084824\n1.616,2.084802\n1.618,2.084781\n1.620,2.084760\n1.622,2.084739\n1.624,2.084718\n1.626,2.084697\n1.628,2.084676\n1.630,2.084655\n1.632,2.084634\n1.634,2.084614\n1.636,2.084593\n1.638,2.084573\n1.640,2.084552\n1.642,2.084532\n1.644,2.084512\n1.646,2.084492\n1.648,2.084471\n1.650,2.084451\n1.652,2.084431\n1.654,2.084412\n1.656,2.084392\n1.658,2.084372\n1.660,2.084352\n1.662,2.084333\n1.664,2.084313\n1.666,2.084294\n1.668,2.084274\n1.670,2.084255\n1.672,2.084236\n1.674,2.084217\n1.676,2.084197\n1.678,2.084178\n1.680,2.084159\n1.682,2.084140\n1.684,2.084122\n1.686,2.084103\n1.688,2.084084\n1.690,2.084066\n1.692,2.084047\n1.694,2.084028\n1.696,2.084010\n1.698,2.083992\n1.700,2.083973\n1.702,2.083955\n1.704,2.083937\n1.706,2.083919\n1.708,2.083901\n1.710,2.083883\n1.712,2.083865\n1.714,2.083847\n1.716,2.083829\n1.718,2.083812\n1.720,2.083794\n1.722,2.083776\n1.724,2.083759\n1.726,2.083741\n1.728,2.083724\n1.730,2.083707\n1.732,2.083689\n1.734,2.083672\n1.736,2.083655\n1.738,2.083638\n1.740,2.083621\n1.742,2.083604\n1.744,2.083587\n1.746,2.083570\n1.748,2.083553\n1.750,2.083536\n1.752,2.083520\n1.754,2.083503\n1.756,2.083486\n1.758,2.083470\n1.760,2.083453\n1.762,2.083437\n1.764,2.083421\n1.766,2.083404\n1.768,2.083388\n1.770,2.083372\n1.772,2.083356\n1.774,2.083340\n1.776,2.083324\n1.778,2.083308\n1.780,2.083292\n1.782,2.083276\n1.784,2.083260\n1.786,2.083244\n1.788,2.083229\n1.790,2.083213\n1.792,2.083198\n1.794,2.083182\n1.796,2.083167\n1.798,2.083151\n1.800,2.083136\n\nwl,k\n0.350,0.000655\n0.352,0.000637\n0.354,0.000619\n0.356,0.000602\n0.358,0.000585\n0.360,0.000569\n0.362,0.000553\n0.364,0.000538\n0.366,0.000523\n0.368,0.000509\n0.370,0.000495\n0.372,0.000482\n0.374,0.000468\n0.376,0.000456\n0.378,0.000443\n0.380,0.000431\n0.382,0.000419\n0.384,0.000408\n0.386,0.000397\n0.388,0.000386\n0.390,0.000376\n0.392,0.000365\n0.394,0.000355\n0.396,0.000346\n0.398,0.000336\n0.400,0.000327\n0.402,0.000318\n0.404,0.000309\n0.406,0.000301\n0.408,0.000292\n0.410,0.000284\n0.412,0.000276\n0.414,0.000269\n0.416,0.000261\n0.418,0.000254\n0.420,0.000247\n0.422,0.000240\n0.424,0.000233\n0.426,0.000226\n0.428,0.000220\n0.430,0.000214\n0.432,0.000207\n0.434,0.000201\n0.436,0.000196\n0.438,0.000190\n0.440,0.000184\n0.442,0.000179\n0.444,0.000173\n0.446,0.000168\n0.448,0.000163\n0.450,0.000158\n0.452,0.000153\n0.454,0.000149\n0.456,0.000144\n0.458,0.000140\n0.460,0.000135\n0.462,0.000131\n0.464,0.000127\n0.466,0.000123\n0.468,0.000119\n0.470,0.000115\n0.472,0.000111\n0.474,0.000108\n0.476,0.000104\n0.478,0.000100\n0.480,0.000100\n0.482,0.000094\n0.484,0.000090\n0.486,0.000087\n0.488,0.000084\n0.490,0.000081\n0.492,0.000078\n0.494,0.000075\n0.496,0.000073\n0.498,0.000070\n0.500,0.000067\n0.502,0.000065\n0.504,0.000062\n0.506,0.000060\n0.508,0.000057\n0.510,0.000055\n0.512,0.000053\n0.514,0.000051\n0.516,0.000048\n0.518,0.000046\n0.520,0.000044\n0.522,0.000042\n0.524,0.000041\n0.526,0.000039\n0.528,0.000037\n0.530,0.000035\n0.532,0.000033\n0.534,0.000032\n0.536,0.000030\n0.538,0.000029\n0.540,0.000027\n0.542,0.000026\n0.544,0.000024\n0.546,0.000023\n0.548,0.000022\n0.550,0.000021\n0.552,0.000019\n0.554,0.000018\n0.556,0.000017\n0.558,0.000016\n0.560,0.000015\n0.562,0.000014\n0.564,0.000013\n0.566,0.000012\n0.568,0.000011\n0.570,0.000010\n0.572,0.000009\n0.574,0.000009\n0.576,0.000008\n0.578,0.000007\n0.580,0.000007\n0.582,0.000006\n0.584,0.000005\n0.586,0.000005\n0.588,0.000004\n0.590,0.000004\n0.592,0.000003\n0.594,0.000003\n0.596,0.000003\n0.598,0.000002\n0.600,0.000002\n0.602,0.000001\n0.604,0.000001\n0.606,0.000001\n0.608,0.000001\n0.610,0.000001\n0.612,0\n0.614,0\n0.616,0\n0.618,0\n0.620,0\n0.622,0\n0.624,0\n0.626,0\n0.628,0\n0.630,0\n0.632,0\n0.634,0\n0.636,0\n0.638,0\n0.640,0\n0.642,0\n0.644,0\n0.646,0\n0.648,0\n0.650,0\n0.652,0\n0.654,0\n0.656,0\n0.658,0\n0.660,0\n0.662,0\n0.664,0\n0.666,0\n0.668,0\n0.670,0\n0.672,0\n0.674,0\n0.676,0\n0.678,0\n0.680,0\n0.682,0\n0.684,0\n0.686,0\n0.688,0\n0.690,0\n0.692,0\n0.694,0\n0.696,0\n0.698,0\n0.700,0\n0.702,0\n0.704,0\n0.706,0\n0.708,0\n0.710,0\n0.712,0\n0.714,0\n0.716,0\n0.718,0\n0.720,0\n0.722,0\n0.724,0\n0.726,0\n0.728,0\n0.730,0\n0.732,0\n0.734,0\n0.736,0\n0.738,0\n0.740,0\n0.742,0\n0.744,0\n0.746,0\n0.748,0\n0.750,0\n0.752,0\n0.754,0\n0.756,0\n0.758,0\n0.760,0\n0.762,0\n0.764,0\n0.766,0\n0.768,0\n0.770,0\n0.772,0\n0.774,0\n0.776,0\n0.778,0\n0.780,0\n0.782,0\n0.784,0\n0.786,0\n0.788,0\n0.790,0\n0.792,0\n0.794,0\n0.796,0\n0.798,0\n0.800,0\n0.802,0\n0.804,0\n0.806,0\n0.808,0\n0.810,0\n0.812,0\n0.814,0\n0.816,0\n0.818,0\n0.820,0\n0.822,0\n0.824,0\n0.826,0\n0.828,0\n0.830,0\n0.832,0\n0.834,0\n0.836,0\n0.838,0\n0.840,0\n0.842,0\n0.844,0\n0.846,0\n0.848,0\n0.850,0\n0.852,0\n0.854,0\n0.856,0\n0.858,0\n0.860,0\n0.862,0\n0.864,0\n0.866,0\n0.868,0\n0.870,0\n0.872,0\n0.874,0\n0.876,0\n0.878,0\n0.880,0\n0.882,0\n0.884,0\n0.886,0\n0.888,0\n0.890,0\n0.892,0\n0.894,0\n0.896,0\n0.898,0\n0.900,0\n0.902,0\n0.904,0\n0.906,0\n0.908,0\n0.910,0\n0.912,0\n0.914,0\n0.916,0\n0.918,0\n0.920,0\n0.922,0\n0.924,0\n0.926,0\n0.928,0\n0.930,0\n0.932,0\n0.934,0\n0.936,0\n0.938,0\n0.940,0\n0.942,0\n0.944,0\n0.946,0\n0.948,0\n0.950,0\n0.952,0\n0.954,0\n0.956,0\n0.958,0\n0.960,0\n0.962,0\n0.964,0\n0.966,0\n0.968,0\n0.970,0\n0.972,0\n0.974,0\n0.976,0\n0.978,0\n0.980,0\n0.982,0\n0.984,0\n0.986,0\n0.988,0\n0.990,0\n0.992,0\n0.994,0\n0.996,0\n0.998,0\n1.000,0\n1.002,0\n1.004,0\n1.006,0\n1.008,0\n1.010,0\n1.012,0\n1.014,0\n1.016,0\n1.018,0\n1.020,0\n1.022,0\n1.024,0\n1.026,0\n1.028,0\n1.030,0\n1.032,0\n1.034,0\n1.036,0\n1.038,0\n1.040,0\n1.042,0\n1.044,0\n1.046,0\n1.048,0\n1.050,0\n1.052,0\n1.054,0\n1.056,0\n1.058,0\n1.060,0\n1.062,0\n1.064,0\n1.066,0\n1.068,0\n1.070,0\n1.072,0\n1.074,0\n1.076,0\n1.078,0\n1.080,0\n1.082,0\n1.084,0\n1.086,0\n1.088,0\n1.090,0\n1.092,0\n1.094,0\n1.096,0\n1.098,0\n1.100,0\n1.102,0\n1.104,0\n1.106,0\n1.108,0\n1.110,0\n1.112,0\n1.114,0\n1.116,0\n1.118,0\n1.120,0\n1.122,0\n1.124,0\n1.126,0\n1.128,0\n1.130,0\n1.132,0\n1.134,0\n1.136,0\n1.138,0\n1.140,0\n1.142,0\n1.144,0\n1.146,0\n1.148,0\n1.150,0\n1.152,0\n1.154,0\n1.156,0\n1.158,0\n1.160,0\n1.162,0\n1.164,0\n1.166,0\n1.168,0\n1.170,0\n1.172,0\n1.174,0\n1.176,0\n1.178,0\n1.180,0\n1.182,0\n1.184,0\n1.186,0\n1.188,0\n1.190,0\n1.192,0\n1.194,0\n1.196,0\n1.198,0\n1.200,0\n1.202,0\n1.204,0\n1.206,0\n1.208,0\n1.210,0\n1.212,0\n1.214,0\n1.216,0\n1.218,0\n1.220,0\n1.222,0\n1.224,0\n1.226,0\n1.228,0\n1.230,0\n1.232,0\n1.234,0\n1.236,0\n1.238,0\n1.240,0\n1.242,0\n1.244,0\n1.246,0\n1.248,0\n1.250,0\n1.252,0\n1.254,0\n1.256,0\n1.258,0\n1.260,0\n1.262,0\n1.264,0\n1.266,0\n1.268,0\n1.270,0\n1.272,0\n1.274,0\n1.276,0\n1.278,0\n1.280,0\n1.282,0\n1.284,0\n1.286,0\n1.288,0\n1.290,0\n1.292,0\n1.294,0\n1.296,0\n1.298,0\n1.300,0\n1.302,0\n1.304,0\n1.306,0\n1.308,0\n1.310,0\n1.312,0\n1.314,0\n1.316,0\n1.318,0\n1.320,0\n1.322,0\n1.324,0\n1.326,0\n1.328,0\n1.330,0\n1.332,0\n1.334,0\n1.336,0\n1.338,0\n1.340,0\n1.342,0\n1.344,0\n1.346,0\n1.348,0\n1.350,0\n1.352,0\n1.354,0\n1.356,0\n1.358,0\n1.360,0\n1.362,0\n1.364,0\n1.366,0\n1.368,0\n1.370,0\n1.372,0\n1.374,0\n1.376,0\n1.378,0\n1.380,0\n1.382,0\n1.384,0\n1.386,0\n1.388,0\n1.390,0\n1.392,0\n1.394,0\n1.396,0\n1.398,0\n1.400,0\n1.402,0\n1.404,0\n1.406,0\n1.408,0\n1.410,0\n1.412,0\n1.414,0\n1.416,0\n1.418,0\n1.420,0\n1.422,0\n1.424,0\n1.426,0\n1.428,0\n1.430,0\n1.432,0\n1.434,0\n1.436,0\n1.438,0\n1.440,0\n1.442,0\n1.444,0\n1.446,0\n1.448,0\n1.450,0\n1.452,0\n1.454,0\n1.456,0\n1.458,0\n1.460,0\n1.462,0\n1.464,0\n1.466,0\n1.468,0\n1.470,0\n1.472,0\n1.474,0\n1.476,0\n1.478,0\n1.480,0\n1.482,0\n1.484,0\n1.486,0\n1.488,0\n1.490,0\n1.492,0\n1.494,0\n1.496,0\n1.498,0\n1.500,0\n1.502,0\n1.504,0\n1.506,0\n1.508,0\n1.510,0\n1.512,0\n1.514,0\n1.516,0\n1.518,0\n1.520,0\n1.522,0\n1.524,0\n1.526,0\n1.528,0\n1.530,0\n1.532,0\n1.534,0\n1.536,0\n1.538,0\n1.540,0\n1.542,0\n1.544,0\n1.546,0\n1.548,0\n1.550,0\n1.552,0\n1.554,0\n1.556,0\n1.558,0\n1.560,0\n1.562,0\n1.564,0\n1.566,0\n1.568,0\n1.570,0\n1.572,0\n1.574,0\n1.576,0\n1.578,0\n1.580,0\n1.582,0\n1.584,0\n1.586,0\n1.588,0\n1.590,0\n1.592,0\n1.594,0\n1.596,0\n1.598,0\n1.600,0\n1.602,0\n1.604,0\n1.606,0\n1.608,0\n1.610,0\n1.612,0\n1.614,0\n1.616,0\n1.618,0\n1.620,0\n1.622,0\n1.624,0\n1.626,0\n1.628,0\n1.630,0\n1.632,0\n1.634,0\n1.636,0\n1.638,0\n1.640,0\n1.642,0\n1.644,0\n1.646,0\n1.648,0\n1.650,0\n1.652,0\n1.654,0\n1.656,0\n1.658,0\n1.660,0\n1.662,0\n1.664,0\n1.666,0\n1.668,0\n1.670,0\n1.672,0\n1.674,0\n1.676,0\n1.678,0\n1.680,0\n1.682,0\n1.684,0\n1.686,0\n1.688,0\n1.690,0\n1.692,0\n1.694,0\n1.696,0\n1.698,0\n1.700,0\n1.702,0\n1.704,0\n1.706,0\n1.708,0\n1.710,0\n1.712,0\n1.714,0\n1.716,0\n1.718,0\n1.720,0\n1.722,0\n1.724,0\n1.726,0\n1.728,0\n1.730,0\n1.732,0\n1.734,0\n1.736,0\n1.738,0\n1.740,0\n1.742,0\n1.744,0\n1.746,0\n1.748,0\n1.750,0\n1.752,0\n1.754,0\n1.756,0\n1.758,0\n1.760,0\n1.762,0\n1.764,0\n1.766,0\n1.768,0\n1.770,0\n1.772,0\n1.774,0\n1.776,0\n1.778,0\n1.780,0\n1.782,0\n1.784,0\n1.786,0\n1.788,0\n1.790,0\n1.792,0\n1.794,0\n1.796,0\n1.798,0\n1.800,0\n',
    # TiO2
    'n_TiO2_wvl0p300-1p69um-Sarkar2019.csv': 'wl,n\n0.3000,2.809982\n0.3010,2.813419\n0.3020,2.816447\n0.3030,2.819065\n0.3040,2.821271\n0.3050,2.823066\n0.3060,2.824450\n0.3070,2.825424\n0.3080,2.825990\n0.3090,2.826151\n0.3100,2.825911\n0.3110,2.825273\n0.3120,2.824241\n0.3130,2.822823\n0.3140,2.821022\n0.3150,2.818847\n0.3160,2.816303\n0.3170,2.813400\n0.3180,2.810145\n0.3190,2.806546\n0.3200,2.802613\n0.3210,2.798357\n0.3220,2.793785\n0.3230,2.788909\n0.3240,2.783740\n0.3250,2.778289\n0.3260,2.772566\n0.3270,2.766583\n0.3280,2.760352\n0.3290,2.753886\n0.3300,2.747194\n0.3310,2.740291\n0.3320,2.733188\n0.3330,2.725897\n0.3340,2.718431\n0.3350,2.710803\n0.3360,2.703024\n0.3370,2.695107\n0.3380,2.687065\n0.3390,2.678910\n0.3400,2.670654\n0.3410,2.662310\n0.3420,2.653890\n0.3430,2.645406\n0.3440,2.636872\n0.3450,2.628298\n0.3460,2.619697\n0.3470,2.611082\n0.3480,2.602464\n0.3490,2.593856\n0.3500,2.585271\n0.3510,2.576720\n0.3520,2.568217\n0.3530,2.559774\n0.3540,2.551405\n0.3550,2.543123\n0.3560,2.534941\n0.3570,2.526875\n0.3580,2.518941\n0.3590,2.511155\n0.3600,2.503537\n0.3610,2.496109\n0.3620,2.488899\n0.3630,2.481942\n0.3640,2.475302\n0.3650,2.469105\n0.3660,2.463245\n0.3670,2.457644\n0.3680,2.452265\n0.3690,2.447081\n0.3700,2.442075\n0.3710,2.437230\n0.3720,2.432534\n0.3730,2.427977\n0.3740,2.423549\n0.3750,2.419242\n0.3760,2.415049\n0.3770,2.410964\n0.3780,2.406981\n0.3790,2.403094\n0.3800,2.399300\n0.3810,2.395594\n0.3820,2.391972\n0.3830,2.388430\n0.3840,2.384965\n0.3850,2.381574\n0.3860,2.378253\n0.3870,2.375001\n0.3880,2.371814\n0.3890,2.368690\n0.3900,2.365628\n0.3910,2.362623\n0.3920,2.359676\n0.3930,2.356783\n0.3940,2.353943\n0.3950,2.351155\n0.3960,2.348416\n0.3970,2.345725\n0.3980,2.343081\n0.3990,2.340482\n0.4000,2.337928\n0.4010,2.335415\n0.4020,2.332945\n0.4030,2.330514\n0.4040,2.328123\n0.4050,2.325770\n0.4060,2.323454\n0.4070,2.321174\n0.4080,2.318929\n0.4090,2.316718\n0.4100,2.314541\n0.4110,2.312397\n0.4120,2.310284\n0.4130,2.308202\n0.4140,2.306150\n0.4150,2.304128\n0.4160,2.302135\n0.4170,2.300170\n0.4180,2.298232\n0.4190,2.296322\n0.4200,2.294437\n0.4210,2.292579\n0.4220,2.290745\n0.4230,2.288936\n0.4240,2.287151\n0.4250,2.285390\n0.4260,2.283652\n0.4270,2.281936\n0.4280,2.280242\n0.4290,2.278570\n0.4300,2.276919\n0.4310,2.275290\n0.4320,2.273680\n0.4330,2.272090\n0.4340,2.270520\n0.4350,2.268969\n0.4360,2.267437\n0.4370,2.265924\n0.4380,2.264428\n0.4390,2.262951\n0.4400,2.261491\n0.4410,2.260048\n0.4420,2.258621\n0.4430,2.257212\n0.4440,2.255818\n0.4450,2.254441\n0.4460,2.253079\n0.4470,2.251733\n0.4480,2.250401\n0.4490,2.249085\n0.4500,2.247783\n0.4510,2.246495\n0.4520,2.245222\n0.4530,2.243962\n0.4540,2.242716\n0.4550,2.241484\n0.4560,2.240264\n0.4570,2.239058\n0.4580,2.237864\n0.4590,2.236683\n0.4600,2.235515\n0.4610,2.234358\n0.4620,2.233213\n0.4630,2.232080\n0.4640,2.230959\n0.4650,2.229850\n0.4660,2.228751\n0.4670,2.227664\n0.4680,2.226587\n0.4690,2.225521\n0.4700,2.224466\n0.4710,2.223421\n0.4720,2.222386\n0.4730,2.221362\n0.4740,2.220347\n0.4750,2.219342\n0.4760,2.218348\n0.4770,2.217362\n0.4780,2.216386\n0.4790,2.215419\n0.4800,2.214461\n0.4810,2.213512\n0.4820,2.212573\n0.4830,2.211642\n0.4840,2.210719\n0.4850,2.209805\n0.4860,2.208900\n0.4870,2.208002\n0.4880,2.207113\n0.4890,2.206232\n0.4900,2.205359\n0.4910,2.204494\n0.4920,2.203636\n0.4930,2.202787\n0.4940,2.201944\n0.4950,2.201109\n0.4960,2.200282\n0.4970,2.199461\n0.4980,2.198648\n0.4990,2.197842\n0.5000,2.197043\n0.5010,2.196251\n0.5020,2.195466\n0.5030,2.194687\n0.5040,2.193915\n0.5050,2.193149\n0.5060,2.192390\n0.5070,2.191637\n0.5080,2.190891\n0.5090,2.190151\n0.5100,2.189417\n0.5110,2.188689\n0.5120,2.187967\n0.5130,2.187251\n0.5140,2.186540\n0.5150,2.185836\n0.5160,2.185137\n0.5170,2.184444\n0.5180,2.183757\n0.5190,2.183075\n0.5200,2.182399\n0.5210,2.181727\n0.5220,2.181062\n0.5230,2.180401\n0.5240,2.179746\n0.5250,2.179096\n0.5260,2.178451\n0.5270,2.177811\n0.5280,2.177176\n0.5290,2.176546\n0.5300,2.175920\n0.5310,2.175300\n0.5320,2.174684\n0.5330,2.174073\n0.5340,2.173467\n0.5350,2.172865\n0.5360,2.172268\n0.5370,2.171675\n0.5380,2.171087\n0.5390,2.170503\n0.5400,2.169924\n0.5410,2.169348\n0.5420,2.168777\n0.5430,2.168211\n0.5440,2.167648\n0.5450,2.167090\n0.5460,2.166535\n0.5470,2.165985\n0.5480,2.165439\n0.5490,2.164896\n0.5500,2.164358\n0.5510,2.163823\n0.5520,2.163293\n0.5530,2.162766\n0.5540,2.162242\n0.5550,2.161723\n0.5560,2.161207\n0.5570,2.160695\n0.5580,2.160187\n0.5590,2.159682\n0.5600,2.159180\n0.5610,2.158682\n0.5620,2.158188\n0.5630,2.157697\n0.5640,2.157209\n0.5650,2.156725\n0.5660,2.156244\n0.5670,2.155766\n0.5680,2.155292\n0.5690,2.154821\n0.5700,2.154353\n0.5710,2.153888\n0.5720,2.153426\n0.5730,2.152968\n0.5740,2.152512\n0.5750,2.152060\n0.5760,2.151610\n0.5770,2.151164\n0.5780,2.150721\n0.5790,2.150280\n0.5800,2.149843\n0.5810,2.149408\n0.5820,2.148976\n0.5830,2.148547\n0.5840,2.148121\n0.5850,2.147697\n0.5860,2.147276\n0.5870,2.146858\n0.5880,2.146443\n0.5890,2.146030\n0.5900,2.145621\n0.5910,2.145213\n0.5920,2.144809\n0.5930,2.144406\n0.5940,2.144007\n0.5950,2.143610\n0.5960,2.143215\n0.5970,2.142823\n0.5980,2.142433\n0.5990,2.142046\n0.6000,2.141661\n0.6010,2.141279\n0.6020,2.140899\n0.6030,2.140521\n0.6040,2.140146\n0.6050,2.139773\n0.6060,2.139402\n0.6070,2.139034\n0.6080,2.138668\n0.6090,2.138304\n0.6100,2.137942\n0.6110,2.137583\n0.6120,2.137226\n0.6130,2.136870\n0.6140,2.136517\n0.6150,2.136167\n0.6160,2.135818\n0.6170,2.135471\n0.6180,2.135126\n0.6190,2.134784\n0.6200,2.134443\n0.6210,2.134105\n0.6220,2.133768\n0.6230,2.133434\n0.6240,2.133101\n0.6250,2.132771\n0.6260,2.132442\n0.6270,2.132115\n0.6280,2.131790\n0.6290,2.131468\n0.6300,2.131146\n0.6310,2.130827\n0.6320,2.130510\n0.6330,2.130194\n0.6340,2.129881\n0.6350,2.129569\n0.6360,2.129259\n0.6370,2.128950\n0.6380,2.128644\n0.6390,2.128339\n0.6400,2.128036\n0.6410,2.127734\n0.6420,2.127434\n0.6430,2.127136\n0.6440,2.126840\n0.6450,2.126545\n0.6460,2.126252\n0.6470,2.125961\n0.6480,2.125671\n0.6490,2.125383\n0.6500,2.125097\n0.6510,2.124811\n0.6520,2.124528\n0.6530,2.124246\n0.6540,2.123966\n0.6550,2.123687\n0.6560,2.123410\n0.6570,2.123134\n0.6580,2.122860\n0.6590,2.122587\n0.6600,2.122316\n0.6610,2.122046\n0.6620,2.121778\n0.6630,2.121511\n0.6640,2.121245\n0.6650,2.120981\n0.6660,2.120719\n0.6670,2.120458\n0.6680,2.120198\n0.6690,2.119939\n0.6700,2.119682\n0.6710,2.119426\n0.6720,2.119172\n0.6730,2.118919\n0.6740,2.118668\n0.6750,2.118417\n0.6760,2.118168\n0.6770,2.117920\n0.6780,2.117674\n0.6790,2.117429\n0.6800,2.117185\n0.6810,2.116942\n0.6820,2.116701\n0.6830,2.116461\n0.6840,2.116222\n0.6850,2.115984\n0.6860,2.115748\n0.6870,2.115513\n0.6880,2.115279\n0.6890,2.115046\n0.6900,2.114814\n0.6910,2.114584\n0.6920,2.114355\n0.6930,2.114126\n0.6940,2.113899\n0.6950,2.113674\n0.6960,2.113449\n0.6970,2.113225\n0.6980,2.113003\n0.6990,2.112782\n0.7000,2.112561\n0.7010,2.112342\n0.7020,2.112124\n0.7030,2.111907\n0.7040,2.111692\n0.7050,2.111477\n0.7060,2.111263\n0.7070,2.111050\n0.7080,2.110839\n0.7090,2.110628\n0.7100,2.110419\n0.7110,2.110210\n0.7120,2.110003\n0.7130,2.109796\n0.7140,2.109591\n0.7150,2.109386\n0.7160,2.109183\n0.7170,2.108980\n0.7180,2.108779\n0.7190,2.108578\n0.7200,2.108378\n0.7210,2.108180\n0.7220,2.107982\n0.7230,2.107785\n0.7240,2.107589\n0.7250,2.107395\n0.7260,2.107201\n0.7270,2.107008\n0.7280,2.106816\n0.7290,2.106624\n0.7300,2.106434\n0.7310,2.106245\n0.7320,2.106056\n0.7330,2.105869\n0.7340,2.105682\n0.7350,2.105496\n0.7360,2.105311\n0.7370,2.105127\n0.7380,2.104944\n0.7390,2.104761\n0.7400,2.104579\n0.7410,2.104399\n0.7420,2.104219\n0.7430,2.104040\n0.7440,2.103862\n0.7450,2.103684\n0.7460,2.103508\n0.7470,2.103332\n0.7480,2.103157\n0.7490,2.102983\n0.7500,2.102809\n0.7510,2.102636\n0.7520,2.102465\n0.7530,2.102293\n0.7540,2.102123\n0.7550,2.101954\n0.7560,2.101785\n0.7570,2.101617\n0.7580,2.101450\n0.7590,2.101283\n0.7600,2.101118\n0.7610,2.100953\n0.7620,2.100788\n0.7630,2.100625\n0.7640,2.100462\n0.7650,2.100300\n0.7660,2.100139\n0.7670,2.099978\n0.7680,2.099818\n0.7690,2.099659\n0.7700,2.099500\n0.7710,2.099343\n0.7720,2.099185\n0.7730,2.099029\n0.7740,2.098873\n0.7750,2.098718\n0.7760,2.098564\n0.7770,2.098410\n0.7780,2.098257\n0.7790,2.098104\n0.7800,2.097953\n0.7810,2.097802\n0.7820,2.097651\n0.7830,2.097502\n0.7840,2.097353\n0.7850,2.097204\n0.7860,2.097056\n0.7870,2.096909\n0.7880,2.096762\n0.7890,2.096616\n0.7900,2.096471\n0.7910,2.096326\n0.7920,2.096182\n0.7930,2.096039\n0.7940,2.095896\n0.7950,2.095754\n0.7960,2.095612\n0.7970,2.095471\n0.7980,2.095330\n0.7990,2.095191\n0.8000,2.095051\n0.8010,2.094913\n0.8020,2.094774\n0.8030,2.094637\n0.8040,2.094500\n0.8050,2.094363\n0.8060,2.094228\n0.8070,2.094092\n0.8080,2.093957\n0.8090,2.093823\n0.8100,2.093690\n0.8110,2.093557\n0.8120,2.093424\n0.8130,2.093292\n0.8140,2.093161\n0.8150,2.093030\n0.8160,2.092900\n0.8170,2.092770\n0.8180,2.092640\n0.8190,2.092512\n0.8200,2.092383\n0.8210,2.092256\n0.8220,2.092129\n0.8230,2.092002\n0.8240,2.091876\n0.8250,2.091750\n0.8260,2.091625\n0.8270,2.091500\n0.8280,2.091376\n0.8290,2.091253\n0.8300,2.091129\n0.8310,2.091007\n0.8320,2.090884\n0.8330,2.090763\n0.8340,2.090642\n0.8350,2.090521\n0.8360,2.090401\n0.8370,2.090281\n0.8380,2.090162\n0.8390,2.090043\n0.8400,2.089925\n0.8410,2.089807\n0.8420,2.089689\n0.8430,2.089572\n0.8440,2.089456\n0.8450,2.089340\n0.8460,2.089224\n0.8470,2.089109\n0.8480,2.088995\n0.8490,2.088880\n0.8500,2.088766\n0.8510,2.088653\n0.8520,2.088540\n0.8530,2.088428\n0.8540,2.088316\n0.8550,2.088204\n0.8560,2.088093\n0.8570,2.087982\n0.8580,2.087872\n0.8590,2.087762\n0.8600,2.087653\n0.8610,2.087544\n0.8620,2.087435\n0.8630,2.087327\n0.8640,2.087219\n0.8650,2.087112\n0.8660,2.087005\n0.8670,2.086898\n0.8680,2.086792\n0.8690,2.086686\n0.8700,2.086581\n0.8710,2.086476\n0.8720,2.086371\n0.8730,2.086267\n0.8740,2.086163\n0.8750,2.086060\n0.8760,2.085957\n0.8770,2.085854\n0.8780,2.085752\n0.8790,2.085650\n0.8800,2.085549\n0.8810,2.085448\n0.8820,2.085347\n0.8830,2.085247\n0.8840,2.085147\n0.8850,2.085047\n0.8860,2.084948\n0.8870,2.084849\n0.8880,2.084751\n0.8890,2.084653\n0.8900,2.084555\n0.8910,2.084457\n0.8920,2.084360\n0.8930,2.084264\n0.8940,2.084167\n0.8950,2.084071\n0.8960,2.083976\n0.8970,2.083880\n0.8980,2.083786\n0.8990,2.083691\n0.9000,2.083597\n0.9010,2.083503\n0.9020,2.083409\n0.9030,2.083316\n0.9040,2.083223\n0.9050,2.083131\n0.9060,2.083038\n0.9070,2.082947\n0.9080,2.082855\n0.9090,2.082764\n0.9100,2.082673\n0.9110,2.082582\n0.9120,2.082492\n0.9130,2.082402\n0.9140,2.082313\n0.9150,2.082223\n0.9160,2.082134\n0.9170,2.082046\n0.9180,2.081957\n0.9190,2.081869\n0.9200,2.081782\n0.9210,2.081694\n0.9220,2.081607\n0.9230,2.081520\n0.9240,2.081434\n0.9250,2.081348\n0.9260,2.081262\n0.9270,2.081176\n0.9280,2.081091\n0.9290,2.081006\n0.9300,2.080921\n0.9310,2.080837\n0.9320,2.080753\n0.9330,2.080669\n0.9340,2.080585\n0.9350,2.080502\n0.9360,2.080420\n0.9370,2.080337\n0.9380,2.080255\n0.9390,2.080172\n0.9400,2.080091\n0.9410,2.080009\n0.9420,2.079928\n0.9430,2.079847\n0.9440,2.079766\n0.9450,2.079686\n0.9460,2.079606\n0.9470,2.079526\n0.9480,2.079447\n0.9490,2.079367\n0.9500,2.079288\n0.9510,2.079210\n0.9520,2.079131\n0.9530,2.079053\n0.9540,2.078975\n0.9550,2.078897\n0.9560,2.078820\n0.9570,2.078743\n0.9580,2.078666\n0.9590,2.078589\n0.9600,2.078513\n0.9610,2.078437\n0.9620,2.078361\n0.9630,2.078285\n0.9640,2.078210\n0.9650,2.078135\n0.9660,2.078060\n0.9670,2.077985\n0.9680,2.077911\n0.9690,2.077837\n0.9700,2.077763\n0.9710,2.077689\n0.9720,2.077616\n0.9730,2.077543\n0.9740,2.077470\n0.9750,2.077397\n0.9760,2.077325\n0.9770,2.077253\n0.9780,2.077181\n0.9790,2.077109\n0.9800,2.077038\n0.9810,2.076967\n0.9820,2.076895\n0.9830,2.076825\n0.9840,2.076754\n0.9850,2.076684\n0.9860,2.076614\n0.9870,2.076544\n0.9880,2.076474\n0.9890,2.076405\n0.9900,2.076336\n0.9910,2.076267\n0.9920,2.076198\n0.9930,2.076130\n0.9940,2.076061\n0.9950,2.075994\n0.9960,2.075926\n0.9970,2.075858\n0.9980,2.075791\n0.9990,2.075724\n1.0000,2.075657\n1.0025,2.075490\n1.0050,2.075325\n1.0075,2.075161\n1.0100,2.074999\n1.0125,2.074838\n1.0150,2.074678\n1.0175,2.074519\n1.0200,2.074362\n1.0225,2.074206\n1.0250,2.074051\n1.0275,2.073897\n1.0300,2.073744\n1.0325,2.073593\n1.0350,2.073443\n1.0375,2.073294\n1.0400,2.073146\n1.0425,2.072999\n1.0450,2.072853\n1.0475,2.072709\n1.0500,2.072565\n1.0525,2.072423\n1.0550,2.072282\n1.0575,2.072141\n1.0600,2.072002\n1.0625,2.071864\n1.0650,2.071727\n1.0675,2.071591\n1.0700,2.071456\n1.0725,2.071322\n1.0750,2.071189\n1.0775,2.071057\n1.0800,2.070926\n1.0825,2.070796\n1.0850,2.070666\n1.0875,2.070538\n1.0900,2.070411\n1.0925,2.070284\n1.0950,2.070159\n1.0975,2.070034\n1.1000,2.069911\n1.1025,2.069788\n1.1050,2.069666\n1.1075,2.069545\n1.1100,2.069425\n1.1125,2.069305\n1.1150,2.069187\n1.1175,2.069069\n1.1200,2.068953\n1.1225,2.068837\n1.1250,2.068722\n1.1275,2.068607\n1.1300,2.068494\n1.1325,2.068381\n1.1350,2.068269\n1.1375,2.068158\n1.1400,2.068047\n1.1425,2.067938\n1.1450,2.067829\n1.1475,2.067721\n1.1500,2.067613\n1.1525,2.067507\n1.1550,2.067400\n1.1575,2.067295\n1.1600,2.067191\n1.1625,2.067087\n1.1650,2.066984\n1.1675,2.066881\n1.1700,2.066780\n1.1725,2.066679\n1.1750,2.066578\n1.1775,2.066479\n1.1800,2.066380\n1.1825,2.066281\n1.1850,2.066184\n1.1875,2.066087\n1.1900,2.065990\n1.1925,2.065894\n1.1950,2.065799\n1.1975,2.065705\n1.2000,2.065611\n1.2025,2.065517\n1.2050,2.065425\n1.2075,2.065333\n1.2100,2.065241\n1.2125,2.065150\n1.2150,2.065060\n1.2175,2.064970\n1.2200,2.064881\n1.2225,2.064793\n1.2250,2.064705\n1.2275,2.064617\n1.2300,2.064530\n1.2325,2.064444\n1.2350,2.064358\n1.2375,2.064273\n1.2400,2.064188\n1.2425,2.064104\n1.2450,2.064020\n1.2475,2.063937\n1.2500,2.063855\n1.2525,2.063772\n1.2550,2.063691\n1.2575,2.063610\n1.2600,2.063529\n1.2625,2.063449\n1.2650,2.063370\n1.2675,2.063291\n1.2700,2.063212\n1.2725,2.063134\n1.2750,2.063056\n1.2775,2.062979\n1.2800,2.062902\n1.2825,2.062826\n1.2850,2.062750\n1.2875,2.062675\n1.2900,2.062600\n1.2925,2.062526\n1.2950,2.062452\n1.2975,2.062378\n1.3000,2.062305\n1.3025,2.062233\n1.3050,2.062161\n1.3075,2.062089\n1.3100,2.062017\n1.3125,2.061947\n1.3150,2.061876\n1.3175,2.061806\n1.3200,2.061736\n1.3225,2.061667\n1.3250,2.061598\n1.3275,2.061530\n1.3300,2.061462\n1.3325,2.061394\n1.3350,2.061327\n1.3375,2.061260\n1.3400,2.061194\n1.3425,2.061128\n1.3450,2.061062\n1.3475,2.060997\n1.3500,2.060932\n1.3525,2.060867\n1.3550,2.060803\n1.3575,2.060739\n1.3600,2.060676\n1.3625,2.060612\n1.3650,2.060550\n1.3675,2.060487\n1.3700,2.060425\n1.3725,2.060364\n1.3750,2.060302\n1.3775,2.060241\n1.3800,2.060181\n1.3825,2.060120\n1.3850,2.060061\n1.3875,2.060001\n1.3900,2.059942\n1.3925,2.059883\n1.3950,2.059824\n1.3975,2.059766\n1.4000,2.059708\n1.4025,2.059650\n1.4050,2.059592\n1.4075,2.059536\n1.4100,2.059479\n1.4125,2.059422\n1.4150,2.059366\n1.4175,2.059310\n1.4200,2.059255\n1.4225,2.059200\n1.4250,2.059145\n1.4275,2.059090\n1.4300,2.059036\n1.4325,2.058982\n1.4350,2.058928\n1.4375,2.058875\n1.4400,2.058822\n1.4425,2.058769\n1.4450,2.058716\n1.4475,2.058664\n1.4500,2.058612\n1.4525,2.058560\n1.4550,2.058509\n1.4575,2.058458\n1.4600,2.058407\n1.4625,2.058356\n1.4650,2.058306\n1.4675,2.058256\n1.4700,2.058206\n1.4725,2.058156\n1.4750,2.058107\n1.4775,2.058058\n1.4800,2.058009\n1.4825,2.057961\n1.4850,2.057912\n1.4875,2.057864\n1.4900,2.057816\n1.4925,2.057769\n1.4950,2.057721\n1.4975,2.057674\n1.5000,2.057628\n1.5025,2.057581\n1.5050,2.057535\n1.5075,2.057489\n1.5100,2.057443\n1.5125,2.057397\n1.5150,2.057352\n1.5175,2.057307\n1.5200,2.057261\n1.5225,2.057217\n1.5250,2.057172\n1.5275,2.057128\n1.5300,2.057084\n1.5325,2.057040\n1.5350,2.056997\n1.5375,2.056953\n1.5400,2.056910\n1.5425,2.056867\n1.5450,2.056824\n1.5475,2.056782\n1.5500,2.056740\n1.5525,2.056697\n1.5550,2.056656\n1.5575,2.056614\n1.5600,2.056572\n1.5625,2.056531\n1.5650,2.056490\n1.5675,2.056449\n1.5700,2.056408\n1.5725,2.056368\n1.5750,2.056328\n1.5775,2.056288\n1.5800,2.056248\n1.5825,2.056208\n1.5850,2.056169\n1.5875,2.056129\n1.5900,2.056090\n1.5925,2.056051\n1.5950,2.056013\n1.5975,2.055974\n1.6000,2.055936\n1.6025,2.055897\n1.6050,2.055860\n1.6075,2.055822\n1.6100,2.055784\n1.6125,2.055747\n1.6150,2.055709\n1.6175,2.055672\n1.6200,2.055635\n1.6225,2.055598\n1.6250,2.055562\n1.6275,2.055526\n1.6300,2.055489\n1.6325,2.055453\n1.6350,2.055417\n1.6375,2.055382\n1.6400,2.055346\n1.6425,2.055311\n1.6450,2.055275\n1.6475,2.055240\n1.6500,2.055206\n1.6525,2.055171\n1.6550,2.055136\n1.6575,2.055102\n1.6600,2.055068\n1.6625,2.055033\n1.6650,2.055000\n1.6675,2.054966\n1.6700,2.054932\n1.6725,2.054899\n1.6750,2.054865\n1.6775,2.054832\n1.6800,2.054799\n1.6825,2.054766\n1.6850,2.054734\n1.6875,2.054701\n1.6900,2.054669\n\nwl,k\n0.3000,0.592784\n0.3010,0.577750\n0.3020,0.562667\n0.3030,0.547550\n0.3040,0.532415\n0.3050,0.517277\n0.3060,0.502151\n0.3070,0.487053\n0.3080,0.471999\n0.3090,0.457002\n0.3100,0.442080\n0.3110,0.427245\n0.3120,0.412513\n0.3130,0.397898\n0.3140,0.383415\n0.3150,0.369075\n0.3160,0.354894\n0.3170,0.340882\n0.3180,0.327054\n0.3190,0.313421\n0.3200,0.299994\n0.3210,0.286784\n0.3220,0.273802\n0.3230,0.261057\n0.3240,0.248560\n0.3250,0.236318\n0.3260,0.224341\n0.3270,0.212636\n0.3280,0.201211\n0.3290,0.190071\n0.3300,0.179225\n0.3310,0.168676\n0.3320,0.158431\n0.3330,0.148493\n0.3340,0.138869\n0.3350,0.129560\n0.3360,0.120570\n0.3370,0.111903\n0.3380,0.103560\n0.3390,0.095544\n0.3400,0.087855\n0.3410,0.080496\n0.3420,0.073466\n0.3430,0.066767\n0.3440,0.060398\n0.3450,0.054359\n0.3460,0.048650\n0.3470,0.043269\n0.3480,0.038216\n0.3490,0.033488\n0.3500,0.029085\n0.3510,0.025004\n0.3520,0.021243\n0.3530,0.017800\n0.3540,0.014672\n0.3550,0.011855\n0.3560,0.009348\n0.3570,0.007147\n0.3580,0.005249\n0.3590,0.003650\n0.3600,0.002345\n0.3610,0.001333\n0.3620,0.000607\n0.3630,0.000165\n0.3640,0.000001\n0.3650,0.000000\n0.3660,0.000000\n0.3670,0.000000\n0.3680,0.000000\n0.3690,0.000000\n0.3700,0.000000\n0.3710,0.000000\n0.3720,0.000000\n0.3730,0.000000\n0.3740,0.000000\n0.3750,0.000000\n0.3760,0.000000\n0.3770,0.000000\n0.3780,0.000000\n0.3790,0.000000\n0.3800,0.000000\n0.3810,0.000000\n0.3820,0.000000\n0.3830,0.000000\n0.3840,0.000000\n0.3850,0.000000\n0.3860,0.000000\n0.3870,0.000000\n0.3880,0.000000\n0.3890,0.000000\n0.3900,0.000000\n0.3910,0.000000\n0.3920,0.000000\n0.3930,0.000000\n0.3940,0.000000\n0.3950,0.000000\n0.3960,0.000000\n0.3970,0.000000\n0.3980,0.000000\n0.3990,0.000000\n0.4000,0.000000\n0.4010,0.000000\n0.4020,0.000000\n0.4030,0.000000\n0.4040,0.000000\n0.4050,0.000000\n0.4060,0.000000\n0.4070,0.000000\n0.4080,0.000000\n0.4090,0.000000\n0.4100,0.000000\n0.4110,0.000000\n0.4120,0.000000\n0.4130,0.000000\n0.4140,0.000000\n0.4150,0.000000\n0.4160,0.000000\n0.4170,0.000000\n0.4180,0.000000\n0.4190,0.000000\n0.4200,0.000000\n0.4210,0.000000\n0.4220,0.000000\n0.4230,0.000000\n0.4240,0.000000\n0.4250,0.000000\n0.4260,0.000000\n0.4270,0.000000\n0.4280,0.000000\n0.4290,0.000000\n0.4300,0.000000\n0.4310,0.000000\n0.4320,0.000000\n0.4330,0.000000\n0.4340,0.000000\n0.4350,0.000000\n0.4360,0.000000\n0.4370,0.000000\n0.4380,0.000000\n0.4390,0.000000\n0.4400,0.000000\n0.4410,0.000000\n0.4420,0.000000\n0.4430,0.000000\n0.4440,0.000000\n0.4450,0.000000\n0.4460,0.000000\n0.4470,0.000000\n0.4480,0.000000\n0.4490,0.000000\n0.4500,0.000000\n0.4510,0.000000\n0.4520,0.000000\n0.4530,0.000000\n0.4540,0.000000\n0.4550,0.000000\n0.4560,0.000000\n0.4570,0.000000\n0.4580,0.000000\n0.4590,0.000000\n0.4600,0.000000\n0.4610,0.000000\n0.4620,0.000000\n0.4630,0.000000\n0.4640,0.000000\n0.4650,0.000000\n0.4660,0.000000\n0.4670,0.000000\n0.4680,0.000000\n0.4690,0.000000\n0.4700,0.000000\n0.4710,0.000000\n0.4720,0.000000\n0.4730,0.000000\n0.4740,0.000000\n0.4750,0.000000\n0.4760,0.000000\n0.4770,0.000000\n0.4780,0.000000\n0.4790,0.000000\n0.4800,0.000000\n0.4810,0.000000\n0.4820,0.000000\n0.4830,0.000000\n0.4840,0.000000\n0.4850,0.000000\n0.4860,0.000000\n0.4870,0.000000\n0.4880,0.000000\n0.4890,0.000000\n0.4900,0.000000\n0.4910,0.000000\n0.4920,0.000000\n0.4930,0.000000\n0.4940,0.000000\n0.4950,0.000000\n0.4960,0.000000\n0.4970,0.000000\n0.4980,0.000000\n0.4990,0.000000\n0.5000,0.000000\n0.5010,0.000000\n0.5020,0.000000\n0.5030,0.000000\n0.5040,0.000000\n0.5050,0.000000\n0.5060,0.000000\n0.5070,0.000000\n0.5080,0.000000\n0.5090,0.000000\n0.5100,0.000000\n0.5110,0.000000\n0.5120,0.000000\n0.5130,0.000000\n0.5140,0.000000\n0.5150,0.000000\n0.5160,0.000000\n0.5170,0.000000\n0.5180,0.000000\n0.5190,0.000000\n0.5200,0.000000\n0.5210,0.000000\n0.5220,0.000000\n0.5230,0.000000\n0.5240,0.000000\n0.5250,0.000000\n0.5260,0.000000\n0.5270,0.000000\n0.5280,0.000000\n0.5290,0.000000\n0.5300,0.000000\n0.5310,0.000000\n0.5320,0.000000\n0.5330,0.000000\n0.5340,0.000000\n0.5350,0.000000\n0.5360,0.000000\n0.5370,0.000000\n0.5380,0.000000\n0.5390,0.000000\n0.5400,0.000000\n0.5410,0.000000\n0.5420,0.000000\n0.5430,0.000000\n0.5440,0.000000\n0.5450,0.000000\n0.5460,0.000000\n0.5470,0.000000\n0.5480,0.000000\n0.5490,0.000000\n0.5500,0.000000\n0.5510,0.000000\n0.5520,0.000000\n0.5530,0.000000\n0.5540,0.000000\n0.5550,0.000000\n0.5560,0.000000\n0.5570,0.000000\n0.5580,0.000000\n0.5590,0.000000\n0.5600,0.000000\n0.5610,0.000000\n0.5620,0.000000\n0.5630,0.000000\n0.5640,0.000000\n0.5650,0.000000\n0.5660,0.000000\n0.5670,0.000000\n0.5680,0.000000\n0.5690,0.000000\n0.5700,0.000000\n0.5710,0.000000\n0.5720,0.000000\n0.5730,0.000000\n0.5740,0.000000\n0.5750,0.000000\n0.5760,0.000000\n0.5770,0.000000\n0.5780,0.000000\n0.5790,0.000000\n0.5800,0.000000\n0.5810,0.000000\n0.5820,0.000000\n0.5830,0.000000\n0.5840,0.000000\n0.5850,0.000000\n0.5860,0.000000\n0.5870,0.000000\n0.5880,0.000000\n0.5890,0.000000\n0.5900,0.000000\n0.5910,0.000000\n0.5920,0.000000\n0.5930,0.000000\n0.5940,0.000000\n0.5950,0.000000\n0.5960,0.000000\n0.5970,0.000000\n0.5980,0.000000\n0.5990,0.000000\n0.6000,0.000000\n0.6010,0.000000\n0.6020,0.000000\n0.6030,0.000000\n0.6040,0.000000\n0.6050,0.000000\n0.6060,0.000000\n0.6070,0.000000\n0.6080,0.000000\n0.6090,0.000000\n0.6100,0.000000\n0.6110,0.000000\n0.6120,0.000000\n0.6130,0.000000\n0.6140,0.000000\n0.6150,0.000000\n0.6160,0.000000\n0.6170,0.000000\n0.6180,0.000000\n0.6190,0.000000\n0.6200,0.000000\n0.6210,0.000000\n0.6220,0.000000\n0.6230,0.000000\n0.6240,0.000000\n0.6250,0.000000\n0.6260,0.000000\n0.6270,0.000000\n0.6280,0.000000\n0.6290,0.000000\n0.6300,0.000000\n0.6310,0.000000\n0.6320,0.000000\n0.6330,0.000000\n0.6340,0.000000\n0.6350,0.000000\n0.6360,0.000000\n0.6370,0.000000\n0.6380,0.000000\n0.6390,0.000000\n0.6400,0.000000\n0.6410,0.000000\n0.6420,0.000000\n0.6430,0.000000\n0.6440,0.000000\n0.6450,0.000000\n0.6460,0.000000\n0.6470,0.000000\n0.6480,0.000000\n0.6490,0.000000\n0.6500,0.000000\n0.6510,0.000000\n0.6520,0.000000\n0.6530,0.000000\n0.6540,0.000000\n0.6550,0.000000\n0.6560,0.000000\n0.6570,0.000000\n0.6580,0.000000\n0.6590,0.000000\n0.6600,0.000000\n0.6610,0.000000\n0.6620,0.000000\n0.6630,0.000000\n0.6640,0.000000\n0.6650,0.000000\n0.6660,0.000000\n0.6670,0.000000\n0.6680,0.000000\n0.6690,0.000000\n0.6700,0.000000\n0.6710,0.000000\n0.6720,0.000000\n0.6730,0.000000\n0.6740,0.000000\n0.6750,0.000000\n0.6760,0.000000\n0.6770,0.000000\n0.6780,0.000000\n0.6790,0.000000\n0.6800,0.000000\n0.6810,0.000000\n0.6820,0.000000\n0.6830,0.000000\n0.6840,0.000000\n0.6850,0.000000\n0.6860,0.000000\n0.6870,0.000000\n0.6880,0.000000\n0.6890,0.000000\n0.6900,0.000000\n0.6910,0.000000\n0.6920,0.000000\n0.6930,0.000000\n0.6940,0.000000\n0.6950,0.000000\n0.6960,0.000000\n0.6970,0.000000\n0.6980,0.000000\n0.6990,0.000000\n0.7000,0.000000\n0.7010,0.000000\n0.7020,0.000000\n0.7030,0.000000\n0.7040,0.000000\n0.7050,0.000000\n0.7060,0.000000\n0.7070,0.000000\n0.7080,0.000000\n0.7090,0.000000\n0.7100,0.000000\n0.7110,0.000000\n0.7120,0.000000\n0.7130,0.000000\n0.7140,0.000000\n0.7150,0.000000\n0.7160,0.000000\n0.7170,0.000000\n0.7180,0.000000\n0.7190,0.000000\n0.7200,0.000000\n0.7210,0.000000\n0.7220,0.000000\n0.7230,0.000000\n0.7240,0.000000\n0.7250,0.000000\n0.7260,0.000000\n0.7270,0.000000\n0.7280,0.000000\n0.7290,0.000000\n0.7300,0.000000\n0.7310,0.000000\n0.7320,0.000000\n0.7330,0.000000\n0.7340,0.000000\n0.7350,0.000000\n0.7360,0.000000\n0.7370,0.000000\n0.7380,0.000000\n0.7390,0.000000\n0.7400,0.000000\n0.7410,0.000000\n0.7420,0.000000\n0.7430,0.000000\n0.7440,0.000000\n0.7450,0.000000\n0.7460,0.000000\n0.7470,0.000000\n0.7480,0.000000\n0.7490,0.000000\n0.7500,0.000000\n0.7510,0.000000\n0.7520,0.000000\n0.7530,0.000000\n0.7540,0.000000\n0.7550,0.000000\n0.7560,0.000000\n0.7570,0.000000\n0.7580,0.000000\n0.7590,0.000000\n0.7600,0.000000\n0.7610,0.000000\n0.7620,0.000000\n0.7630,0.000000\n0.7640,0.000000\n0.7650,0.000000\n0.7660,0.000000\n0.7670,0.000000\n0.7680,0.000000\n0.7690,0.000000\n0.7700,0.000000\n0.7710,0.000000\n0.7720,0.000000\n0.7730,0.000000\n0.7740,0.000000\n0.7750,0.000000\n0.7760,0.000000\n0.7770,0.000000\n0.7780,0.000000\n0.7790,0.000000\n0.7800,0.000000\n0.7810,0.000000\n0.7820,0.000000\n0.7830,0.000000\n0.7840,0.000000\n0.7850,0.000000\n0.7860,0.000000\n0.7870,0.000000\n0.7880,0.000000\n0.7890,0.000000\n0.7900,0.000000\n0.7910,0.000000\n0.7920,0.000000\n0.7930,0.000000\n0.7940,0.000000\n0.7950,0.000000\n0.7960,0.000000\n0.7970,0.000000\n0.7980,0.000000\n0.7990,0.000000\n0.8000,0.000000\n0.8010,0.000000\n0.8020,0.000000\n0.8030,0.000000\n0.8040,0.000000\n0.8050,0.000000\n0.8060,0.000000\n0.8070,0.000000\n0.8080,0.000000\n0.8090,0.000000\n0.8100,0.000000\n0.8110,0.000000\n0.8120,0.000000\n0.8130,0.000000\n0.8140,0.000000\n0.8150,0.000000\n0.8160,0.000000\n0.8170,0.000000\n0.8180,0.000000\n0.8190,0.000000\n0.8200,0.000000\n0.8210,0.000000\n0.8220,0.000000\n0.8230,0.000000\n0.8240,0.000000\n0.8250,0.000000\n0.8260,0.000000\n0.8270,0.000000\n0.8280,0.000000\n0.8290,0.000000\n0.8300,0.000000\n0.8310,0.000000\n0.8320,0.000000\n0.8330,0.000000\n0.8340,0.000000\n0.8350,0.000000\n0.8360,0.000000\n0.8370,0.000000\n0.8380,0.000000\n0.8390,0.000000\n0.8400,0.000000\n0.8410,0.000000\n0.8420,0.000000\n0.8430,0.000000\n0.8440,0.000000\n0.8450,0.000000\n0.8460,0.000000\n0.8470,0.000000\n0.8480,0.000000\n0.8490,0.000000\n0.8500,0.000000\n0.8510,0.000000\n0.8520,0.000000\n0.8530,0.000000\n0.8540,0.000000\n0.8550,0.000000\n0.8560,0.000000\n0.8570,0.000000\n0.8580,0.000000\n0.8590,0.000000\n0.8600,0.000000\n0.8610,0.000000\n0.8620,0.000000\n0.8630,0.000000\n0.8640,0.000000\n0.8650,0.000000\n0.8660,0.000000\n0.8670,0.000000\n0.8680,0.000000\n0.8690,0.000000\n0.8700,0.000000\n0.8710,0.000000\n0.8720,0.000000\n0.8730,0.000000\n0.8740,0.000000\n0.8750,0.000000\n0.8760,0.000000\n0.8770,0.000000\n0.8780,0.000000\n0.8790,0.000000\n0.8800,0.000000\n0.8810,0.000000\n0.8820,0.000000\n0.8830,0.000000\n0.8840,0.000000\n0.8850,0.000000\n0.8860,0.000000\n0.8870,0.000000\n0.8880,0.000000\n0.8890,0.000000\n0.8900,0.000000\n0.8910,0.000000\n0.8920,0.000000\n0.8930,0.000000\n0.8940,0.000000\n0.8950,0.000000\n0.8960,0.000000\n0.8970,0.000000\n0.8980,0.000000\n0.8990,0.000000\n0.9000,0.000000\n0.9010,0.000000\n0.9020,0.000000\n0.9030,0.000000\n0.9040,0.000000\n0.9050,0.000000\n0.9060,0.000000\n0.9070,0.000000\n0.9080,0.000000\n0.9090,0.000000\n0.9100,0.000000\n0.9110,0.000000\n0.9120,0.000000\n0.9130,0.000000\n0.9140,0.000000\n0.9150,0.000000\n0.9160,0.000000\n0.9170,0.000000\n0.9180,0.000000\n0.9190,0.000000\n0.9200,0.000000\n0.9210,0.000000\n0.9220,0.000000\n0.9230,0.000000\n0.9240,0.000000\n0.9250,0.000000\n0.9260,0.000000\n0.9270,0.000000\n0.9280,0.000000\n0.9290,0.000000\n0.9300,0.000000\n0.9310,0.000000\n0.9320,0.000000\n0.9330,0.000000\n0.9340,0.000000\n0.9350,0.000000\n0.9360,0.000000\n0.9370,0.000000\n0.9380,0.000000\n0.9390,0.000000\n0.9400,0.000000\n0.9410,0.000000\n0.9420,0.000000\n0.9430,0.000000\n0.9440,0.000000\n0.9450,0.000000\n0.9460,0.000000\n0.9470,0.000000\n0.9480,0.000000\n0.9490,0.000000\n0.9500,0.000000\n0.9510,0.000000\n0.9520,0.000000\n0.9530,0.000000\n0.9540,0.000000\n0.9550,0.000000\n0.9560,0.000000\n0.9570,0.000000\n0.9580,0.000000\n0.9590,0.000000\n0.9600,0.000000\n0.9610,0.000000\n0.9620,0.000000\n0.9630,0.000000\n0.9640,0.000000\n0.9650,0.000000\n0.9660,0.000000\n0.9670,0.000000\n0.9680,0.000000\n0.9690,0.000000\n0.9700,0.000000\n0.9710,0.000000\n0.9720,0.000000\n0.9730,0.000000\n0.9740,0.000000\n0.9750,0.000000\n0.9760,0.000000\n0.9770,0.000000\n0.9780,0.000000\n0.9790,0.000000\n0.9800,0.000000\n0.9810,0.000000\n0.9820,0.000000\n0.9830,0.000000\n0.9840,0.000000\n0.9850,0.000000\n0.9860,0.000000\n0.9870,0.000000\n0.9880,0.000000\n0.9890,0.000000\n0.9900,0.000000\n0.9910,0.000000\n0.9920,0.000000\n0.9930,0.000000\n0.9940,0.000000\n0.9950,0.000000\n0.9960,0.000000\n0.9970,0.000000\n0.9980,0.000000\n0.9990,0.000000\n1.0000,0.000000\n1.0025,0.000000\n1.0050,0.000000\n1.0075,0.000000\n1.0100,0.000000\n1.0125,0.000000\n1.0150,0.000000\n1.0175,0.000000\n1.0200,0.000000\n1.0225,0.000000\n1.0250,0.000000\n1.0275,0.000000\n1.0300,0.000000\n1.0325,0.000000\n1.0350,0.000000\n1.0375,0.000000\n1.0400,0.000000\n1.0425,0.000000\n1.0450,0.000000\n1.0475,0.000000\n1.0500,0.000000\n1.0525,0.000000\n1.0550,0.000000\n1.0575,0.000000\n1.0600,0.000000\n1.0625,0.000000\n1.0650,0.000000\n1.0675,0.000000\n1.0700,0.000000\n1.0725,0.000000\n1.0750,0.000000\n1.0775,0.000000\n1.0800,0.000000\n1.0825,0.000000\n1.0850,0.000000\n1.0875,0.000000\n1.0900,0.000000\n1.0925,0.000000\n1.0950,0.000000\n1.0975,0.000000\n1.1000,0.000000\n1.1025,0.000000\n1.1050,0.000000\n1.1075,0.000000\n1.1100,0.000000\n1.1125,0.000000\n1.1150,0.000000\n1.1175,0.000000\n1.1200,0.000000\n1.1225,0.000000\n1.1250,0.000000\n1.1275,0.000000\n1.1300,0.000000\n1.1325,0.000000\n1.1350,0.000000\n1.1375,0.000000\n1.1400,0.000000\n1.1425,0.000000\n1.1450,0.000000\n1.1475,0.000000\n1.1500,0.000000\n1.1525,0.000000\n1.1550,0.000000\n1.1575,0.000000\n1.1600,0.000000\n1.1625,0.000000\n1.1650,0.000000\n1.1675,0.000000\n1.1700,0.000000\n1.1725,0.000000\n1.1750,0.000000\n1.1775,0.000000\n1.1800,0.000000\n1.1825,0.000000\n1.1850,0.000000\n1.1875,0.000000\n1.1900,0.000000\n1.1925,0.000000\n1.1950,0.000000\n1.1975,0.000000\n1.2000,0.000000\n1.2025,0.000000\n1.2050,0.000000\n1.2075,0.000000\n1.2100,0.000000\n1.2125,0.000000\n1.2150,0.000000\n1.2175,0.000000\n1.2200,0.000000\n1.2225,0.000000\n1.2250,0.000000\n1.2275,0.000000\n1.2300,0.000000\n1.2325,0.000000\n1.2350,0.000000\n1.2375,0.000000\n1.2400,0.000000\n1.2425,0.000000\n1.2450,0.000000\n1.2475,0.000000\n1.2500,0.000000\n1.2525,0.000000\n1.2550,0.000000\n1.2575,0.000000\n1.2600,0.000000\n1.2625,0.000000\n1.2650,0.000000\n1.2675,0.000000\n1.2700,0.000000\n1.2725,0.000000\n1.2750,0.000000\n1.2775,0.000000\n1.2800,0.000000\n1.2825,0.000000\n1.2850,0.000000\n1.2875,0.000000\n1.2900,0.000000\n1.2925,0.000000\n1.2950,0.000000\n1.2975,0.000000\n1.3000,0.000000\n1.3025,0.000000\n1.3050,0.000000\n1.3075,0.000000\n1.3100,0.000000\n1.3125,0.000000\n1.3150,0.000000\n1.3175,0.000000\n1.3200,0.000000\n1.3225,0.000000\n1.3250,0.000000\n1.3275,0.000000\n1.3300,0.000000\n1.3325,0.000000\n1.3350,0.000000\n1.3375,0.000000\n1.3400,0.000000\n1.3425,0.000000\n1.3450,0.000000\n1.3475,0.000000\n1.3500,0.000000\n1.3525,0.000000\n1.3550,0.000000\n1.3575,0.000000\n1.3600,0.000000\n1.3625,0.000000\n1.3650,0.000000\n1.3675,0.000000\n1.3700,0.000000\n1.3725,0.000000\n1.3750,0.000000\n1.3775,0.000000\n1.3800,0.000000\n1.3825,0.000000\n1.3850,0.000000\n1.3875,0.000000\n1.3900,0.000000\n1.3925,0.000000\n1.3950,0.000000\n1.3975,0.000000\n1.4000,0.000000\n1.4025,0.000000\n1.4050,0.000000\n1.4075,0.000000\n1.4100,0.000000\n1.4125,0.000000\n1.4150,0.000000\n1.4175,0.000000\n1.4200,0.000000\n1.4225,0.000000\n1.4250,0.000000\n1.4275,0.000000\n1.4300,0.000000\n1.4325,0.000000\n1.4350,0.000000\n1.4375,0.000000\n1.4400,0.000000\n1.4425,0.000000\n1.4450,0.000000\n1.4475,0.000000\n1.4500,0.000000\n1.4525,0.000000\n1.4550,0.000000\n1.4575,0.000000\n1.4600,0.000000\n1.4625,0.000000\n1.4650,0.000000\n1.4675,0.000000\n1.4700,0.000000\n1.4725,0.000000\n1.4750,0.000000\n1.4775,0.000000\n1.4800,0.000000\n1.4825,0.000000\n1.4850,0.000000\n1.4875,0.000000\n1.4900,0.000000\n1.4925,0.000000\n1.4950,0.000000\n1.4975,0.000000\n1.5000,0.000000\n1.5025,0.000000\n1.5050,0.000000\n1.5075,0.000000\n1.5100,0.000000\n1.5125,0.000000\n1.5150,0.000000\n1.5175,0.000000\n1.5200,0.000000\n1.5225,0.000000\n1.5250,0.000000\n1.5275,0.000000\n1.5300,0.000000\n1.5325,0.000000\n1.5350,0.000000\n1.5375,0.000000\n1.5400,0.000000\n1.5425,0.000000\n1.5450,0.000000\n1.5475,0.000000\n1.5500,0.000000\n1.5525,0.000000\n1.5550,0.000000\n1.5575,0.000000\n1.5600,0.000000\n1.5625,0.000000\n1.5650,0.000000\n1.5675,0.000000\n1.5700,0.000000\n1.5725,0.000000\n1.5750,0.000000\n1.5775,0.000000\n1.5800,0.000000\n1.5825,0.000000\n1.5850,0.000000\n1.5875,0.000000\n1.5900,0.000000\n1.5925,0.000000\n1.5950,0.000000\n1.5975,0.000000\n1.6000,0.000000\n1.6025,0.000000\n1.6050,0.000000\n1.6075,0.000000\n1.6100,0.000000\n1.6125,0.000000\n1.6150,0.000000\n1.6175,0.000000\n1.6200,0.000000\n1.6225,0.000000\n1.6250,0.000000\n1.6275,0.000000\n1.6300,0.000000\n1.6325,0.000000\n1.6350,0.000000\n1.6375,0.000000\n1.6400,0.000000\n1.6425,0.000000\n1.6450,0.000000\n1.6475,0.000000\n1.6500,0.000000\n1.6525,0.000000\n1.6550,0.000000\n1.6575,0.000000\n1.6600,0.000000\n1.6625,0.000000\n1.6650,0.000000\n1.6675,0.000000\n1.6700,0.000000\n1.6725,0.000000\n1.6750,0.000000\n1.6775,0.000000\n1.6800,0.000000\n1.6825,0.000000\n1.6850,0.000000\n1.6875,0.000000\n1.6900,0.000000\n',
}

EMBEDDED_N_MODEL_FILENAME_ALIASES = {
    # Older/default names used in some versions of this script.
    "n_AlGaAs_Papatryfonos2021.csv": "n_AlGaAs_0p26-1p88_Papatryfonos2021.csv",
    "n_GaP_Khmelevskaia2021.csv": "n_GaP_0p235-1p7um_Khmelevskaia2021.csv",
    "n_InGaP_Ferrini2002_EPI61.csv": "n_InGaP_wvl0p7-24p8_Ferrini2002_EPI61_sellmeier.csv",
    "n_LiNbO3_o_Zelmon1997.csv": "n_LiNbO3-o_0p4-5um_Zelmon1997.csv",
    "n_LiNbO3-o_Zelmon1997.csv": "n_LiNbO3-o_0p4-5um_Zelmon1997.csv",
    "n_SiN_Beliaev2022.csv": "n_SiNnsto_wvl0p211-1p688_Beliaev_2022.csv",
    "n_SiNnsto_Beliaev2022.csv": "n_SiNnsto_wvl0p211-1p688_Beliaev_2022.csv",
    "n_SiO2_Malitson.csv": "n_SiO2_wvl0p21-6p7um_Malitson1965.csv",
    "n_SiO2_0p21-6p7um_Malitson1965.csv": "n_SiO2_wvl0p21-6p7um_Malitson1965.csv",
    "n_Ta2O5_Gao2012.csv": "n_Ta2O5_wvl0p35-1p80um_Gao2012.csv",
    "n_TiO2_Sarkar2019.csv": "n_TiO2_wvl0p300-1p69um-Sarkar2019.csv",
}




def _save_current_spectral_state():
    return {
        "frequencies_THz": np.array(frequencies_THz, dtype=float).copy(),
        "wavelengths_um": np.array(wavelengths_um, dtype=float).copy(),
        "FREQ_START_THz": float(FREQ_START_THz),
        "FREQ_STOP_THz": float(FREQ_STOP_THz),
        "WAVELENGTH_START_UM": float(WAVELENGTH_START_UM),
        "WAVELENGTH_STOP_UM": float(WAVELENGTH_STOP_UM),
        "WAVELENGTH_STEP_UM": float(WAVELENGTH_STEP_UM),
    }


def _restore_spectral_state(state):
    global frequencies_THz, wavelengths_um
    global FREQ_START_THz, FREQ_STOP_THz, WAVELENGTH_START_UM, WAVELENGTH_STOP_UM, WAVELENGTH_STEP_UM
    frequencies_THz = np.array(state["frequencies_THz"], dtype=float).copy()
    wavelengths_um = np.array(state["wavelengths_um"], dtype=float).copy()
    FREQ_START_THz = float(state["FREQ_START_THz"])
    FREQ_STOP_THz = float(state["FREQ_STOP_THz"])
    WAVELENGTH_START_UM = float(state["WAVELENGTH_START_UM"])
    WAVELENGTH_STOP_UM = float(state["WAVELENGTH_STOP_UM"])
    WAVELENGTH_STEP_UM = float(state["WAVELENGTH_STEP_UM"])


def main():
    global CORE_MATERIAL_NAME, SUBSTRATE_MATERIAL_NAME, TOP_CLADDING_MATERIAL_NAME
    global _MATERIAL_SYSTEM_BATCH_AUTORUN
    global _CURRENT_MATERIAL_SYSTEM_INDEX, _CURRENT_MATERIAL_SYSTEM_TOTAL
    global _MATERIAL_SYSTEM_BATCH_ROOT_DIR
    global _MATERIAL_SYSTEM_GUI_CONTEXTS

    if not RUN_MATERIAL_SYSTEM_SWEEP:
        run_single_material_system()
        return

    systems = material_systems_to_run_as_tuples()
    if not systems:
        raise ValueError("RUN_MATERIAL_SYSTEM_SWEEP=True, but MATERIAL_SYSTEMS_TO_RUN is empty.")

    original_materials = (CORE_MATERIAL_NAME, SUBSTRATE_MATERIAL_NAME, TOP_CLADDING_MATERIAL_NAME)
    original_spectral_state = _save_current_spectral_state()
    _MATERIAL_SYSTEM_BATCH_ROOT_DIR = build_material_system_batch_root_folder() if len(systems) > 1 else None
    _MATERIAL_SYSTEM_GUI_CONTEXTS = []

    try:
        for i, (core, substrate, top) in enumerate(systems, start=1):
            _restore_spectral_state(original_spectral_state)
            _CURRENT_MATERIAL_SYSTEM_INDEX = i
            _CURRENT_MATERIAL_SYSTEM_TOTAL = len(systems)
            CORE_MATERIAL_NAME = str(core)
            SUBSTRATE_MATERIAL_NAME = str(substrate)
            TOP_CLADDING_MATERIAL_NAME = str(top)

            # Keep the old single-sweep user experience: the normal pre-run summary
            # is printed by run_single_material_system(). The material-system list is
            # now just another sweep variable inside that same summary.
            if i > 1:
                _MATERIAL_SYSTEM_BATCH_AUTORUN = bool(MATERIAL_SYSTEM_SWEEP_SINGLE_CONFIRMATION)
                print("\n" + "=" * 78)
                print(f"Continuing material-system sweep {i}/{len(systems)}: {CORE_MATERIAL_NAME}-{SUBSTRATE_MATERIAL_NAME}-{TOP_CLADDING_MATERIAL_NAME}")
                if MATERIAL_SYSTEM_SWEEP_SINGLE_CONFIRMATION:
                    print("Single-confirmation mode is ON, so this system runs automatically.")
                else:
                    print("Single-confirmation mode is OFF, so this system will ask for confirmation.")
                print("=" * 78)
            else:
                _MATERIAL_SYSTEM_BATCH_AUTORUN = False

            completed = run_single_material_system()
            if i == 1 and completed is False:
                print("Material-system sweep cancelled by user. No output folders were created for remaining systems.")
                break

        if len(_MATERIAL_SYSTEM_GUI_CONTEXTS) > 1:
            try:
                plt.close("all")
            except Exception:
                pass
            try:
                open_material_system_batch_gui(_MATERIAL_SYSTEM_GUI_CONTEXTS)
            except Exception as exc:
                print(f"Could not open material-system batch GUI: {exc}")
    finally:
        CORE_MATERIAL_NAME, SUBSTRATE_MATERIAL_NAME, TOP_CLADDING_MATERIAL_NAME = original_materials
        _restore_spectral_state(original_spectral_state)
        _CURRENT_MATERIAL_SYSTEM_INDEX = None
        _CURRENT_MATERIAL_SYSTEM_TOTAL = None
        _MATERIAL_SYSTEM_BATCH_AUTORUN = False
        _MATERIAL_SYSTEM_BATCH_ROOT_DIR = None


if __name__ == "__main__":
    main()
