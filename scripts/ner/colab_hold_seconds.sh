#!/usr/bin/env bash
set -eu
case "${1:?pass the Colab GPU type}" in
    T4) echo 600 ;;
    L4) echo 420 ;;
    *) echo 300 ;;
esac
