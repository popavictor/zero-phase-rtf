#!/usr/bin/env bash
# Builds GstPEAQ (Holters & Zoelzer, DAFx-15; https://github.com/HSU-ANT/gstpeaq) without
# autotools: compiles the GStreamer plugin and the "peaq" command line tool directly.
#
# macOS (Homebrew):  brew install gstreamer pkg-config     then   bash scripts/build_gstpeaq.sh
# Linux (Debian/Ubuntu): apt install libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
#                        gstreamer1.0-plugins-good          then   bash scripts/build_gstpeaq.sh
#
# Result:  tools/gstpeaq/peaq             command line tool
#          tools/gstpeaq/plugins/         the plugin (libgstpeaq.so / .dylib)
#          tools/peaq                     wrapper that sets GST_PLUGIN_PATH and runs peaq;
#                                         used by experiments/rev_peaq.py
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/tools/gstpeaq"
SRC="$OUT/src"
mkdir -p "$OUT/plugins"

if [ "$(uname)" = "Darwin" ] && command -v brew >/dev/null; then
  export PKG_CONFIG_PATH="$(brew --prefix)/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
fi
PKGS="gstreamer-1.0 gstreamer-base-1.0 gstreamer-fft-1.0"
if ! pkg-config --exists $PKGS; then
  echo "GStreamer development files not found ($PKGS)."
  echo "macOS: brew install gstreamer pkg-config"
  echo "Linux: sudo apt install libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev gstreamer1.0-plugins-good"
  exit 1
fi

if [ ! -d "$SRC/.git" ]; then
  rm -rf "$SRC"
  git clone --depth 1 https://github.com/HSU-ANT/gstpeaq.git "$SRC"
fi

# config.h normally written by ./configure
cat > "$SRC/src/config.h" <<'EOF'
#define PACKAGE "gstpeaq"
#define PACKAGE_NAME "GstPEAQ"
#define PACKAGE_VERSION "0.6.1"
#define PACKAGE_STRING "GstPEAQ 0.6.1"
#define PACKAGE_BUGREPORT "martin.holters@hsu-hh.de"
#define PACKAGE_URL "http://ant.hsu-hh.de/gstpeaq"
#define VERSION "0.6.1"
#define STDC_HEADERS 1
#define HAVE_LIBM 1
#define HAVE_MALLOC 1
EOF

CFLAGS="-O2 -DHAVE_CONFIG_H -I. $(pkg-config --cflags $PKGS)"   # relative: the folder name may contain spaces
cd "$SRC/src"
if [ "$(uname)" = "Darwin" ]; then
  LIB="$OUT/plugins/libgstpeaq.dylib"; SHARED="-dynamiclib"
else
  LIB="$OUT/plugins/libgstpeaq.so"; SHARED="-shared -fPIC"
fi
cc $SHARED $CFLAGS -o "$LIB" gstpeaq.c gstpeaqplugin.c earmodel.c leveladapter.c modpatt.c \
   fftearmodel.c fbearmodel.c movaccum.c movs.c nn.c $(pkg-config --libs $PKGS) -lm
cc $CFLAGS -o "$OUT/peaq" peaq.c $(pkg-config --libs gstreamer-1.0) -lm

cat > "$ROOT/tools/peaq" <<EOF
#!/usr/bin/env bash
export GST_PLUGIN_PATH="$OUT/plugins\${GST_PLUGIN_PATH:+:\$GST_PLUGIN_PATH}"
exec "$OUT/peaq" "\$@"
EOF
chmod +x "$ROOT/tools/peaq"

echo "built: $OUT/peaq and $LIB"
if GST_PLUGIN_PATH="$OUT/plugins" gst-inspect-1.0 peaq >/dev/null 2>&1; then
  echo "GStreamer finds the plugin: OK"
else
  echo "warning: gst-inspect-1.0 does not list the plugin 'peaq' (try: GST_PLUGIN_PATH=$OUT/plugins gst-inspect-1.0 peaq)"
fi
echo "use: python experiments/rev_peaq.py --wav-dir /path/to/musdb18hq/test --setting B"
