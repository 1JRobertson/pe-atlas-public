#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
engine=${SLICER_BUNDLE:-/Applications/Slicer.app}
bundle=${PE_ATLAS_BUNDLE:-"$PWD/build/PE Atlas.app"}
engine=$(cd "$engine" && pwd -P)
test -x "$engine/Contents/MacOS/Slicer"
test -x "$engine/Contents/bin/PythonSlicer"
contents="$bundle/Contents"
assets="$contents/Resources/PEAtlas"
mkdir -p "$contents/MacOS" "$assets/tools" "$assets/models" "$assets/tests"
ln -sfn "$engine" "$contents/Resources/SlicerEngine.app"
engine_arch=$(/usr/bin/lipo -archs "$engine/Contents/MacOS/Slicer")
if [[ "$engine_arch" == *" "* ]]; then engine_arch=$(uname -m); fi
vendor="$assets/vendor/$engine_arch"
if [[ ! -d "$vendor/scikit_image-0.25.2.dist-info" || ! -d "$vendor/lazy_loader-0.4.dist-info" ]]; then
  uv pip install --target "$vendor" --python-version 3.12 --python-platform "$engine_arch-apple-darwin" \
    --only-binary :all: --no-deps scikit-image==0.25.2 lazy-loader==0.4
fi
cp workstation.py "$assets/"
cp tools/artery_landmarks.py tools/artery_picking.py tools/arterial_evidence.py tools/appearance.py tools/branch_unfold.py tools/forest.py tools/grid.py tools/lung_cutaway.py tools/prepare_case.py tools/spotlight_comparison.py "$assets/tools/"
cp tools/{aanet_cpu,arterial_patches,artery_graph,artery_trace,cpu_convolution,distal_tip_trace,distal_waypoint,native_proposals,run_aanet,trace_review}.py "$assets/tools/"
clang -O3 -dynamiclib -arch x86_64 -arch arm64 tools/forest.c -o "$assets/tools/libforest.dylib"
cp README.md LICENSE "$assets/"
cp tests/fumpe-results.json tests/anatomy-results.json "$assets/tests/"
cp models/{appearance,atlas-native-proposals,atlas-arterial-patches}.npz "$assets/models/"
clang -O2 launcher.c -o "$contents/MacOS/PEAtlas"
plist="$contents/Info.plist"
/usr/bin/plutil -create xml1 "$plist"
for pair in 'CFBundleExecutable PEAtlas' 'CFBundleIdentifier local.peatlas.public' 'CFBundleName PE Atlas' "CFBundleDisplayName $(basename "$bundle" .app)" 'CFBundlePackageType APPL' 'CFBundleVersion 1' 'CFBundleShortVersionString 0.3.0'; do
  /usr/bin/plutil -insert "${pair%% *}" -string "${pair#* }" "$plist"
done
printf '%s\n' "$bundle"
