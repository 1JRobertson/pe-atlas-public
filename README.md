# PE Atlas

**A local macOS 3D workstation for reviewing CT pulmonary angiograms (CTPAs) and auditing pulmonary embolism (PE) detection models on native source grids.**

PE Atlas links a 3D pulmonary artery surface to the original axial CT and a coronal reformat, runs locally on top of [3D Slicer](https://www.slicer.org/), and keeps scans and model outputs on your machine.

![PE Atlas 3D artery fly-through showing linked 3D pulmonary tree, axial CT, perpendicular cross-section, and straightened 305 mm vessel scrub bar](demo/artery-flythrough.gif)

*Synchronized 3D artery fly-through from the pulmonary trunk into a distal posterior basal branch, linking the 3D centerline to the source axial CT, perpendicular cross-section, and straightened longitudinal scrub bar. [Watch full-resolution MP4 (1360×850, 24 fps)](https://github.com/1JRobertson/pe-atlas-public/releases/download/research-v1/artery-flythrough.mp4).*

> **Scope & limits:** PE Atlas is a **research workstation and model-audit tool**—not a clinical diagnostic device, and **not** a standalone competitive original PE neural network. Most detection strength in the optional combined runner comes from plugging in an external published model ([AANet](https://github.com/guojiajeremy/AANet)) and checking/reranking its alerts against the native CT and vessel masks. Standalone heuristics, a compact 3D CNN pilot, and tiny-clot transfer limits are documented candidly below.

## What the workstation does

- **Linked 3D artery & native CT review:** Click any point on the 3D pulmonary artery model to jump directly to the exact physical coordinate on the source axial slice and coronal reformat. Verified across oblique and reversed slice storage orders.
- **Interactive artery tracing:** Click two points on an axial CT to trace an arterial path (`Trace artery`), scrub along the route in 3D and CT with the distance slider, and drop a correction waypoint with **Adjust path** if a preview takes a wrong turn.
- **Lung Cutaway & Spotlight:** Sweep an interactive CT cutting plane through a 3D lung volume, pin a point, and inspect an 80 mm close-up across axial, coronal, and sagittal planes.
- **Local outline editing:** Draw, erase, undo, and save contour corrections locally alongside immutable source CT and optional violet expert reference masks.
- **Optional local model-audit runner:** Run a pinned, SHA-256-verified CPU build of external [AANet](https://github.com/guojiajeremy/AANet/tree/13b1fbcb6c067ef0800070a64e51254accfbfbf2) paired with Atlas native-CT source checks, learned reranking, and a bright-lumen small-clot pair search. Every alert jumps straight to its source CT slice.

## Evaluation, baselines, and what fell short

Detection results are separated by named pipeline so external models are never conflated with standalone Atlas components.

### Detection benchmarks & archived development replays

| Pipeline / Experiment | Cohort & scoring rule | Reported result | Key limits & caveats |
| --- | --- | --- | --- |
| **Standalone Atlas (contrast-supported red)** | 3 held-out positive FUMPE scans (`PAT004, 006, 007`, 8 expert regions; [JSON](tests/anatomy-results.json)) | Touched **5/8** regions; cut non-overlapping flags **68 → 6** (of 11) | Covered only **2.5%** of expert voxels (**0.047** pooled Dice); all-positive small set |
| **Standalone Atlas amber vs. external AANet** | 20 CAD-PE scans (130 lesions, 6 tiny 10–49 mm³), retrospective sweep at **≤1 false/repeat mark per scan** | External **AANet:** **88/130** exact hits (**0/6** tiny)<br>**Atlas amber (volume):** **26/130** (**0/6** tiny)<br>**Atlas amber + source check:** **32/130** (**0/6** tiny) | Reused archive cohort; standalone Atlas lags published AANet badly; neither reaches tiny clots at low burden |
| **Combined Atlas + external AANet replay** | 10 CAD-PE check scans (`031–040`, 74 lesions, 2 tiny 10–49 mm³; calibrated on `021–030`) | External **AANet alone:** **52/74** (**0/2** tiny, **0.80** false/repeat/scan)<br>**+ Atlas source check & 1 rerank slot:** **57/74** (**0/2** tiny, **0.70**/scan)<br>**+ cached small-clot pair search:** **58/74** (**1/2** tiny, one 45.23 mm³ clot, **0.70**/scan) | Reused development scans; no independent named-artery check; CAD-PE `031` overlapped upstream branch-model training (removing `031` leaves **58** hits, **1/2** tiny, **6** false/repeat marks across 9 scans); cached pair search only ran on **2/10** scans (the two with tiny contours) |
| **Original compact 3D CNN pilot** *(not shipped)* | Trained from scratch on 3,594 native patches (22 scans), tested on 6 calibration scans | **0/7** tiny contours before ranking (vs. **3/7** for stock pool); **1** exact hit overall at ≤6 false/duplicate marks (vs. **5** baseline) | Failed development gate; abandoned rather than shipped |
| **Frozen Duke 3D U-Net reference** *(research comparator)* | 21 evaluation scans (162 expert regions, 70 below 50 mm³), ≥10% region overlap | Raised covered regions from **26/162 → 66/162** (+9 unmatched contours) | Useful baseline for larger clots, but only **1/70** small regions (<50 mm³) reached 10% overlap with either method |

> **Important difference in the packaged public runner:** The public app builds candidate lists fresh from each new scan (`tools/run_aanet.py`) and does not run the separate archived research queue that supplied an extra 4 mm prior-candidate exclusion list in the 58-hit development replay. That 58-hit figure describes the archived replay, not a validated clinical benchmark.

### Tracing & workstation geometry checks

- **What is verified:** Native-grid physical transforms on oblique and reversed CT storage, off-artery/vein tracing refusals, undo/redo and persisted contour edits, and single-job `flock` + SHA-256 asset verification (`tests/`).
- **Measured geometry limits (PARSE replays):**
  - Long automatic upstream-to-tip tracing completed **648/1,250** paths (~52%) across 4 scans.
  - Under 1 mm simulated click error, short click-assisted tracing succeeded on **502/679** routes (2 scans); single-click waypoint adjustment raised proximal daughter-and-tip success from **110/373 to 125/373** (6 scans); near-edge tip recovery raised it from **505/1,622 to 581/1,622** (13 scans), with refusals kept in the denominators.
  - Higher whole-mask artery Dice did **not** guarantee better paths: an external PARSE U-Net raised mean Dice from **0.825 to 0.878** on 6 scans while dropping correct long assisted routes from **240/680 to 118/680**.
  - **Unmeasured:** Actual human review time and diagnostic benefit have not yet been tested in a reader study.

### Why detector tuning paused

1. **Standalone models aren't competitive with published whole-scan baselines:** Standalone Atlas heuristics and the small 3D CNN pilot trailed external AANet and Duke by a wide margin on archive scans.
2. **Tiny-clot tweaks didn't transfer:** Several small-clot (10–49 mm³) ranking and pairing rules tuned on reused archive cases failed to reproduce gains on held-out transfer cohorts.
3. **Independent labels are the real bottleneck:** Further heuristic tuning on reused public scans risks overfitting. Meaningful detector progress requires fresh, multi-site thin-section CTPAs with independently adjudicated lesion contours and named parent arteries.

## Architecture highlights

- **App & packaging:** Dedicated [3D Slicer](https://www.slicer.org/) 5.10 window ([`workstation.py`](workstation.py)), minimal C launcher ([`launcher.c`](launcher.c)), and macOS `.app` bundle builder ([`build.sh`](build.sh)).
- **Geometry & tracing:** Native-grid arterial centerlines, oblique/reversed storage handling, distal tip tracing, and waypoint correction ([`tools/artery_graph.py`](tools/artery_graph.py), [`tools/distal_tip_trace.py`](tools/distal_tip_trace.py), [`tools/distal_waypoint.py`](tools/distal_waypoint.py), [`tools/trace_review.py`](tools/trace_review.py)).
- **Offline inference & safety:** C-compiled random-forest evaluator ([`tools/forest.c`](tools/forest.c)), bounded-memory tiled CPU AANet runner with SHA-256 verification and `flock` single-volume serialization ([`tools/run_aanet.py`](tools/run_aanet.py), [`tools/native_proposals.py`](tools/native_proposals.py), [`tools/arterial_patches.py`](tools/arterial_patches.py)).

## Quickstart: run the FUMPE example

1. Install [3D Slicer 5.10.0](https://download.slicer.org/?version=5.10.0) in `/Applications` and Apple's Command Line Tools (`xcode-select --install`) if `clang` is unavailable. An Intel Slicer build on Apple Silicon needs Rosetta.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then build the macOS app bundle from this repository:

   ```sh
   ./build.sh
   ```

3. Download [`fumpe-pat003.zip`](https://github.com/1JRobertson/pe-atlas-public/releases/download/research-v1/fumpe-pat003.zip) from the release (leave it zipped), install it using Python 3.9+, and launch the app:

   ```sh
   python3 tools/install_demo.py "$HOME/Downloads/fumpe-pat003.zip"
   open "build/PE Atlas.app"
   ```

The example installs **FUMPE PAT003** (native CT volume, TotalSegmentator pulmonary artery model, automated candidate proposals, and the published expert outline) under `~/Library/Application Support/PE Atlas Public/Cases`.

- Set `SLICER_BUNDLE` before `./build.sh` to point at a non-default Slicer path (keep Slicer at its build-time path).
- Set `PE_ATLAS_HOME` before running `install_demo.py` and launching the app executable directly to use an isolated study folder.
- Tested on Apple Silicon macOS with 3D Slicer 5.10.0 (Intel).

## Explore the workstation

- **3D → CT jump:** Click anywhere on the 3D pulmonary artery to center the axial CT and coronal reformat on that physical coordinate. Scroll the axial slice with the mouse wheel or **A** / **D**; press **R** to reset the 3D view.
- **Lung Cutaway & Spotlight:** Open **Lung Cutaway** to sweep a plane through the CT, click to pin a point, and open **Spotlight** for a synchronized 3-plane 80 mm close-up.
- **Expert reference & editing:** Toggle **⋯ → Display → Expert outlines** to show the FUMPE reference in violet, and open **⋯ → Edit outlines** to draw, erase, undo, and save local corrections.
- **Artery tracing:** Open **⋯ → Trace artery**, click a starting point on the artery in the axial CT, scroll to a second point, and click it. Drag the distance slider to inspect the path in 3D and CT, or use **Adjust path** to drop a correction waypoint. Points farther than 45 mm require an incoming branch to be followed first.

Named vessel guides and paired longitudinal scans require additional study files; the PAT003 example contains a single scan.

## Optional local AANet audit runner

On Apple Silicon, install the isolated Python runtime and SHA-256-pinned [AANet](https://github.com/guojiajeremy/AANet/tree/13b1fbcb6c067ef0800070a64e51254accfbfbf2) weights into the app's local support folder:

```sh
./tools/install_aanet.sh
```

Then open **FUMPE PAT003** and choose **⋯ → Experimental clot detector → Run on this scan**. Each resulting alert in that menu jumps directly to its source CT coordinate. Inference runs one scan at a time on CPU and can take several minutes; only setup requires internet access, and scans never leave your computer.

To audit another prepared study, place a native-grid `ct.nii.gz`, its `source.json`, and a matching `vessels/lung_arteries.nii.gz` in the app's `Cases` folder (an optional `vessels/lung_veins.nii.gz` enables the vein exclusion check), then run **⋯ → Analyze CT** to build the standard review layers.

## Verification & tests

Synthetic unit tests cover anisotropic arterial wall/lumen grading, oblique/reversed CT distal-tip routing and refusals, and the combined reranking / paired-search logic:

```sh
# Geometry & distal-tip tracing (using Slicer's Python and vendored scikit-image)
PYTHONPATH="build/PE Atlas.app/Contents/Resources/PEAtlas/vendor/x86_64" \
  /Applications/Slicer.app/Contents/bin/PythonSlicer tests/distal_tip_trace.py
/Applications/Slicer.app/Contents/bin/PythonSlicer tests/arterial_geometry.py

# Reranking, paired recovery, duplicate suppression & patch inference (after install_aanet.sh)
"$HOME/Library/Application Support/PE Atlas Public/AANet/python/bin/python" tests/combined_detector.py
```

The end-to-end packaged app smoke test lives in [`tests/public_review_smoke.py`](tests/public_review_smoke.py).

## Credits and licensing

- **PE Atlas:** Source code and documentation are available under the [PE Atlas Research and Education License](LICENSE). Research and education use is free; resale, paid access, and inclusion in a paid product or service require separate written permission from the copyright holder.
- **FUMPE PAT003 example:** Uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), reformatted from Patient03 of the FUMPE dataset by Mojtaba Masoudi, Hamid-Reza Pourreza, Mehdi Saadatmand-Tarzjan, Noushin Eftekhari, Fateme Shafiee Zargar, and Masoud Pezeshki Rad ([dataset](https://doi.org/10.6084/m9.figshare.c.4107803) · [data descriptor](https://doi.org/10.1038/sdata.2018.180)).
- **Upstream tools & models:** Uses your local [3D Slicer](https://www.slicer.org/) installation and [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) for the example arterial mask. The optional [AANet model and code](https://github.com/guojiajeremy/AANet/tree/13b1fbcb6c067ef0800070a64e51254accfbfbf2) are fetched directly from the authors' repository; GitHub lists Apache 2.0 for that repository, though the pinned tree contains no license file—confirm terms with the authors before redistributing those assets.
- **Optional Atlas parameter files:** `models/atlas-native-proposals.npz` and `models/atlas-arterial-patches.npz` contain trained parameters and normalization constants derived from research data in [RSPECT](https://registry.opendata.aws/rsna-pulmonary-embolism-detection/), [CAD-PE](https://arxiv.org/abs/2003.13440), and [READ-PE](https://doi.org/10.6084/m9.figshare.c.6033134.v1).
