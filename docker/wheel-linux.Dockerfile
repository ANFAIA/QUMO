# Linux wheel of the Python package. Ubuntu 22.04: the Mojo compiler needs a newer libstdc++ than the
# glibc 2.34 distributions ship. tools/build_wheel.py refuses a binary that needs glibc above 2.34.
# The build always runs on the host's own architecture and cross-compiles for the other one: emulating
# x86_64 on Apple silicon does not finish the Mojo compile.
# Run from the repo root:  make wheel-linux WHEEL_PLATFORM=linux/amd64   (or linux/arm64)
FROM --platform=$BUILDPLATFORM ubuntu:22.04 AS build

ARG TARGETARCH
ARG BUILDARCH
ARG MOJO_VERSION
ARG MAX_VERSION
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates make patchelf python3-venv unzip \
    && if [ "$TARGETARCH" != "$BUILDARCH" ]; then \
        arch=$([ "$TARGETARCH" = amd64 ] && echo x86-64 || echo aarch64) \
        && apt-get install -y --no-install-recommends \
            "gcc-$arch-linux-gnu" "binutils-$arch-linux-gnu" "libc6-dev-$TARGETARCH-cross"; \
    fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /qumo
RUN python3 -m venv .venv \
    && .venv/bin/pip install -q "mojo==${MOJO_VERSION}" "max-mojo-libs==${MAX_VERSION}" "max-core==${MAX_VERSION}"
# the target's Modular runtime, to link against (not packaged in the wheel)
RUN arch=$([ "$TARGETARCH" = amd64 ] && echo x86_64 || echo aarch64) \
    && .venv/bin/pip download -q --no-deps --only-binary=:all: --platform "manylinux_2_34_$arch" \
        "mojo-compiler==${MOJO_VERSION}" "max-core==${MAX_VERSION}" -d /tmp/target \
    && for w in /tmp/target/*.whl; do unzip -q -o -j "$w" '*/modular/lib/*.so' -d /opt/target-libs; done

COPY . .
RUN arch=$([ "$TARGETARCH" = amd64 ] && echo x86_64 || echo aarch64) \
    && make wheel PYTHON=.venv/bin/python WHEEL_ARGS="--arch $arch --runtime-libs /opt/target-libs"

FROM scratch
COPY --from=build /qumo/build/dist/ /
