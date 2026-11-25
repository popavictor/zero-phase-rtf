# Zero-phase EQ timing self-test on the ESP32-S3 (ESP-IDF v5.5).
#   idf.py set-target esp32s3      (once)
#   idf.py -p PORT build flash monitor
cmake_minimum_required(VERSION 3.16)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
# Build only the components this program needs (no Wi-Fi, Bluetooth, ...).
idf_build_set_property(MINIMAL_BUILD ON)
project(zp_selftest_esp32)
