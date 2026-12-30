#!/usr/bin/env bash
# Called by ot.sh install for the team's trusted x86_64 development kit.
set -eo pipefail
cd "$OT_OFFLINE_DIR"
llvm=llvm-f6ded0be-ubuntu-x64
for file in ot-src.tar.xz "$llvm-ot.tar.xz" rpms.tar; do
    awk -v file="$file" '$2 == file {print $1 "  " file}' SHA256SUMS | sha256sum -c -
done
source /etc/os-release
if [[ $(uname -m) != x86_64 || ${ID,,} != openeuler || $VERSION != '24.03 (LTS-SP4)' ]]; then
    echo '此离线开发包只适用于 x86_64 openEuler 24.03 LTS-SP4。' >&2
    exit 2
fi
mkdir "$OT_HOME"
mkdir "$OT_HOME/headers"
tar -xf rpms.tar -C "$OT_HOME/headers"
(
    cd "$OT_HOME/headers"
    sha256sum -c rpms.sha256
    rpmkeys --checksig --verbose ./*.rpm
    for rpm in ./*.rpm; do
        rpm2archive - < "$rpm" | tar xzf - --wildcards './usr/include/*' './usr/lib64/*'
    done
    for lib in libz.so.1.2.13 libxml2.so.2.11.9 liblzma.so.5.4.7 libzstd.so.1.5.5; do
        test -f "/usr/lib64/$lib"
        ln -sfn "/usr/lib64/$lib" "usr/lib64/$lib"
    done
    ln -sfn /usr/lib64/libffi.so.8 usr/lib64/libffi.so.8.1.2
    for lib in z xml2 lzma zstd ffi; do test -f "usr/lib64/lib$lib.so"; done
)
"$PYTHON" -m tarfile -e ot-src.tar.xz "$OT_HOME"
if [[ -n ${1:-} ]]; then git -C "$OT_HOME/AS" apply "$1"; fi
"$PYTHON" -m tarfile -e "$llvm-ot.tar.xz" "$OT_HOME"
export CMAKE_INCLUDE_PATH="$OT_HOME/headers/usr/include:$OT_HOME/headers/usr/include/libxml2"
export CMAKE_LIBRARY_PATH="$OT_HOME/headers/usr/lib64"
export CPATH="$CMAKE_INCLUDE_PATH${CPATH:+:$CPATH}" LIBRARY_PATH="$CMAKE_LIBRARY_PATH${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LLVM_SYSPATH="$OT_HOME/$llvm"
cd "$OT_HOME"
test -s revisions.txt
bash build.sh all
