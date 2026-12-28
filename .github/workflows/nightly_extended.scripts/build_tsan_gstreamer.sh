#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-2.1-only
#
# Build GLib and GStreamer of this Ubuntu release with TSan, from the source
# packages of the distribution, and export them to the next workflow steps.
# deb-src must be enabled in APT.
#
# Argument 1 ($1): the directory to install into

set -eu

prefix="$1"
work=$(mktemp -d)
cd "$work"
apt-get -o Acquire::Retries=3 source glib2.0 gstreamer1.0 gst-plugins-base1.0

export PKG_CONFIG_PATH="$prefix/lib/pkgconfig"
export PATH="$prefix/bin:$PATH"
export LD_LIBRARY_PATH="$prefix/lib"
# The tools of this build run during the build.
export TSAN_OPTIONS=report_bugs=0

# Argument 1: the source directory, the others: options of meson
build() {
  local dir="$1"
  shift
  pushd "$dir"
  setarch -R meson setup b --prefix="$prefix" --libdir=lib --wrap-mode=nodownload \
    --buildtype=debugoptimized -Db_sanitize=thread -Db_lundef=false "$@"
  setarch -R meson install -C b
  popd
}

build "$(echo glib2.0-*/)" -Dtests=false -Dintrospection=disabled \
  -Dselinux=disabled -Dlibmount=disabled -Dman-pages=disabled \
  -Ddocumentation=false -Dnls=disabled
build "$(echo gstreamer1.0-*/)" -Dauto_features=disabled -Dcheck=enabled -Dtools=enabled
build "$(echo gst-plugins-base1.0-*/)" -Dauto_features=disabled \
  -Dapp=enabled -Dtools=enabled -Dorc=enabled -Dvideotestsrc=enabled \
  -Daudiotestsrc=enabled -Dvideoconvertscale=enabled -Daudioconvert=enabled \
  -Daudioresample=enabled -Daudiorate=enabled -Dvideorate=enabled \
  -Dtypefind=enabled -Dplayback=enabled -Dtcp=enabled -Dgio=enabled -Dadder=enabled

system_plugins="/usr/lib/$(dpkg-architecture -qDEB_HOST_MULTIARCH)/gstreamer-1.0"
echo "$prefix/bin" >> "$GITHUB_PATH"
{
  echo "PKG_CONFIG_PATH=$PKG_CONFIG_PATH"
  echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
  echo "GST_PLUGIN_SYSTEM_PATH_1_0=$prefix/lib/gstreamer-1.0:$system_plugins"
} >> "$GITHUB_ENV"
