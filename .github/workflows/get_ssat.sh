#!/bin/bash
set -e

# Retry a transient server error, which wget regards as final by default.
download() {
  wget --tries=5 --waitretry=10 --timeout=60 --retry-connrefused \
    --retry-on-http-error=429,500,502,503,504 "$1"
}

pushd /usr/bin/
download https://raw.githubusercontent.com/myungjoo/SSAT/main/ssat.sh
download https://raw.githubusercontent.com/myungjoo/SSAT/main/ssat-api.sh
chmod 755 ssat*.sh
ln -s ssat.sh ssat
popd

mkdir -p /tmp/bmp2png
pushd /tmp/bmp2png
download https://raw.githubusercontent.com/myungjoo/SSAT/main/util/bmp2png.c
download https://raw.githubusercontent.com/myungjoo/SSAT/main/util/meson.build
meson setup build
ninja -C build
cp build/bmp2png /usr/bin
popd
