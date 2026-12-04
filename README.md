# PE Atlas

PE Atlas is a macOS research app for exploring CT pulmonary angiograms. Click
the 3D pulmonary artery model to jump to the corresponding axial image and
coronal reformat. The app runs locally using 3D Slicer. Use it for research and
education only.

## Run the FUMPE example

1. Install [3D Slicer 5.10.0](https://download.slicer.org/?version=5.10.0) in
   `/Applications` and install Apple's Command Line Tools (`xcode-select --install`)
   if `clang` is unavailable. An Intel Slicer build on Apple Silicon needs Rosetta.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
   From the PE Atlas source folder, build the app.

   ```sh
   ./build.sh
   ```

3. Download [`fumpe-pat003.zip`](https://github.com/1JRobertson/pe-atlas-public/releases/download/research-v1/fumpe-pat003.zip)
   from the release and leave it zipped. Install the example using Python 3.9 or newer.

   ```sh
   python3 tools/install_demo.py "$HOME/Downloads/fumpe-pat003.zip"
   open "build/PE Atlas.app"
   ```

The example includes a CT volume, pulmonary artery model, automated proposals,
and the published expert outline. PE Atlas opens **FUMPE PAT003** from
`~/Library/Application Support/PE Atlas Public/Cases`. Set `SLICER_BUNDLE` when
building to use a different Slicer app path. Set `PE_ATLAS_HOME` before running
the installer and launching the executable directly to use a different study
folder. Keep the Slicer installation at its build-time path. The source build
was tested on Apple Silicon with Slicer 5.10.0 (Intel).

## Explore the case

- Click the 3D artery to jump to the source CT or scroll the axial image with the mouse or **A** and **D**.
- Open **Lung Cutaway** to move a plane through the CT. Pin a point to inspect it in **Spotlight**.
- Enable **⋯ → Display → Expert outlines** to show the FUMPE reference in violet.
- Open **⋯ → Edit outlines** to brush corrections. Edits save locally in the study folder.

- Open **⋯ → Trace artery**, click a start on the artery in the axial CT,
  then scroll to a second point and click it. Move the distance slider to review
  the path in 3D and on the CT. Use **Adjust path** to add a point at a wrong
  turn. A point farther than 45 mm requires an incoming branch to be followed
  first.

Named vessel guides and paired scans require additional case data. The PAT003
example contains one scan.

## Optional experimental clot detector

On Apple Silicon, install the detector into the same local support folder as
the app. This downloads the pinned AANet model and its Python runtime.

```sh
./tools/install_aanet.sh
```

Open the FUMPE demo and select **⋯ → Experimental clot detector → Run on this
scan**. Each result in that menu opens the original CT at the alert. The
detector processes one study at a time on CPU and can take several minutes.
Only the setup step needs internet access. Scans and results stay on this
computer.

To run on another prepared study, supply a native-grid `ct.nii.gz`, its
`source.json`, and a matching `vessels/lung_arteries.nii.gz` in the app's
`Cases` folder. A vein mask at `vessels/lung_veins.nii.gz` enables the additional
vein check. The public app's **Analyze CT** command prepares the standard review
layers for a registered study. An artery mask is required for both detectors.

The detector checks AANet's candidates using the original CT and vessel
maps. It can keep one additional alert after reranking. It also searches the
native CT for small defects and checks for a bright, connected stretch of
artery between two candidates before adding an alert. It skips candidates
near existing alerts.

This builds the candidate lists from each new scan. The earlier 58-hit
development replay used saved AANet outputs and reused a separate research
queue for the small-clot pair search on two scans. That figure describes that
replay. The public demo verifies installation and source-image jumps.

## Detector limits

The standard candidate overlays come from an experimental classifier trained on eight FUMPE
cases. On three further held-out scans, its higher-suspicion layer touched five
of eight expert regions and covered about 2.5% of the expert-labeled voxels.
Six of eleven flags had no overlap with an expert lesion. See the
[evaluation results](tests/anatomy-results.json) for methods and per-case
counts. These small research evaluations cannot establish clinical performance.

## Credits and licensing

PE Atlas source code and documentation are available under the
[PE Atlas Research and Education License](LICENSE). Research and education use
is free. Resale, paid access, and inclusion in a paid product or service
require separate written permission from the copyright holder.
The FUMPE-derived example and model use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The example reformats the public Patient03 CT and expert mask from the FUMPE
dataset by Mojtaba Masoudi, Hamid-Reza Pourreza, Mehdi Saadatmand-Tarzjan,
Noushin Eftekhari, Fateme Shafiee Zargar, and Masoud Pezeshki Rad. See the
[dataset](https://doi.org/10.6084/m9.figshare.c.4107803) and
[data descriptor](https://doi.org/10.1038/sdata.2018.180).

The app uses [3D Slicer](https://www.slicer.org/) from your local installation.
The example arterial mask was generated with
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator). Upstream
projects retain their own licenses. The optional
[AANet model and code](https://github.com/guojiajeremy/AANet/tree/13b1fbcb6c067ef0800070a64e51254accfbfbf2)
are fetched directly from the authors' repository. GitHub lists Apache 2.0 for
that repository, and the pinned tree contains no license file. Confirm the terms
with the authors before redistributing those assets.

The two optional Atlas model files contain trained parameters and
normalization values. Training used research data from
[RSPECT](https://registry.opendata.aws/rsna-pulmonary-embolism-detection/),
[CAD-PE](https://arxiv.org/abs/2003.13440), and
[READ-PE](https://doi.org/10.6084/m9.figshare.c.6033134.v1).
