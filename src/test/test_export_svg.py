"""Unit tests for client-side vector-first SVG export in ``assets/export_svg.js``."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import textwrap

import pytest

EXPORT_SVG_JS = (
    Path(__file__).resolve().parents[1] / "treetracer" / "assets" / "export_svg.js"
)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_export_svg_vector_conversion_and_raster_fallback():
    harness = textwrap.dedent(
        r"""
        const assert = require("assert");
        const fs = require("fs");

        const src = fs.readFileSync(process.argv[1], "utf8");
        const loadExportSvg = new Function(
          "window", "document", "TextEncoder", "btoa", "Blob", "URL", "setTimeout",
          src
        );

        function makeEnv(gd, { withBridge = true } = {}) {
          const calls = [];
          const saves = [];
          const downloads = [];

          const windowObj = {
            dash_clientside: { no_update: Symbol("no_update") },
            Plotly: {
              toImage: async (target, opts) => {
                calls.push({ target, opts });
                // Simulate Plotly.newPlot writing into layout/data objects if not cloned
                if (target !== gd) {
                  if (target.data[0]) target.data[0].uid = "mutated";
                  if (target.layout.xaxis) target.layout.xaxis._touched = true;
                  if (target.layout.xaxis2) target.layout.xaxis2._touched = true;
                  if (target.layout.scene) target.layout.scene._touched = true;
                }
                return "data:image/svg+xml," + encodeURIComponent("<svg/>");
              },
            },
          };
          if (withBridge) {
            windowObj.pywebview = {
              api: {
                save_download: async (filename, b64) => {
                  saves.push({ filename, b64 });
                  return { path: "/tmp/" + filename };
                },
              },
            };
          }

          const documentObj = {
            getElementById: (id) => (id === "test-graph" ? gd : null),
            createElement: () => ({
              click() { downloads.push(this.download); },
            }),
            body: {
              appendChild() {},
              removeChild() {},
            },
          };

          loadExportSvg(
            windowObj,
            documentObj,
            TextEncoder,
            (s) => Buffer.from(s, "binary").toString("base64"),
            class { constructor(parts) { this.parts = parts; } },
            { createObjectURL: () => "blob:mock", revokeObjectURL() {} },
            () => 0
          );
          return { windowObj, calls, saves, downloads };
        }

        (async () => {
          // 1. Clade scatter below threshold with Plotly 6 bdata encoding -> vector SVG
          const gdScatter = {
            classList: { contains: (c) => c === "js-plotly-plot" },
            data: [
              { type: "scattergl", mode: "markers", x: { dtype: "f8", bdata: "AA==" }, y: { dtype: "f8", bdata: "AA==" } },
              { type: "scatter", mode: "markers", x: [0.5], y: [0.5] },
            ],
            _fullData: [
              { type: "scattergl", mode: "markers", visible: true, _length: 1000 },
              { type: "scatter", mode: "markers", visible: true, _length: 1 },
            ],
            layout: {
              template: "plotly_white",
              xaxis: { title: "G1" },
              yaxis: { title: "G2" },
            },
            _fullLayout: {
              width: 800,
              height: 450,
              xaxis: { range: [0.1, 0.9] },
              yaxis: { range: [0.2, 0.8] },
            },
            _context: { locale: "en" },
          };
          {
            const { windowObj, calls } = makeEnv(gdScatter);
            const notif = await windowObj.ttExportSvg("test-graph", "clade_frequencies.svg");
            assert.strictEqual(calls.length, 1);
            const { target, opts } = calls[0];
            assert.notStrictEqual(target, gdScatter);
            assert.strictEqual(target.data[0].type, "scatter");
            assert.strictEqual(target.data[1].type, "scatter");
            assert.deepStrictEqual(target.layout.xaxis.range, [0.1, 0.9]);
            assert.strictEqual(target.layout.xaxis.autorange, false);
            assert.deepStrictEqual(target.layout.yaxis.range, [0.2, 0.8]);
            assert.strictEqual(target.layout.template, "plotly_white");
            assert.strictEqual(target.config.locale, "en");
            assert.deepStrictEqual(opts, { format: "svg", width: 800, height: 450 });
            // Live graph must not be mutated
            assert.strictEqual(gdScatter.data[0].type, "scattergl");
            assert.strictEqual(gdScatter.data[0].uid, undefined);
            assert.strictEqual(gdScatter.layout.xaxis._touched, undefined);
            assert.strictEqual(gdScatter.layout.xaxis.range, undefined);
            assert.strictEqual(notif.props.color, "green");
            assert.ok(!notif.props.message.includes("rasterized"));
          }

          // 2. Tanglegram below line-vertex & marker limits -> vector SVG
          const gdTangle = {
            classList: { contains: (c) => c === "js-plotly-plot" },
            data: [
              { type: "scattergl", mode: "lines", x: new Float64Array(9000), y: new Float64Array(9000) },
              { type: "scattergl", mode: "markers", x: new Float64Array(500), y: new Float64Array(500) },
            ],
            layout: {},
            _fullLayout: { width: 1000, height: 600, xaxis: { range: [-0.05, 2.55] }, yaxis: { range: [0, 500] } },
          };
          {
            const { windowObj, calls } = makeEnv(gdTangle);
            const notif = await windowObj.ttExportSvg("test-graph", "tanglegram.svg");
            assert.strictEqual(calls[0].target.data[0].type, "scatter");
            assert.strictEqual(calls[0].target.data[1].type, "scatter");
            assert.ok(!notif.props.message.includes("rasterized"));
          }

          // 3. Above marker threshold (bdata + _fullData._length) -> raster fallback + toast note
          const gdHugeMarkers = {
            classList: { contains: (c) => c === "js-plotly-plot" },
            data: [{ type: "scattergl", mode: "markers", x: { dtype: "f8", bdata: "AA==" } }],
            _fullData: [{ type: "scattergl", mode: "markers", visible: true, _length: 10001 }],
            layout: {},
            _fullLayout: { width: 800, height: 450 },
          };
          {
            const { windowObj, calls } = makeEnv(gdHugeMarkers);
            const notif = await windowObj.ttExportSvg("test-graph", "clade_frequencies.svg");
            assert.strictEqual(calls[0].target, gdHugeMarkers);
            assert.strictEqual(notif.props.color, "green");
            assert.ok(notif.props.message.includes("rasterized data layer"));
          }

          // 4. Above line-vertex threshold (e.g., 100k-taxon tanglegram) -> raster fallback in browser mode too
          const gdHugeLines = {
            classList: { contains: (c) => c === "js-plotly-plot" },
            data: [{ type: "scattergl", mode: "lines", x: { dtype: "f8", bdata: "AA==" } }],
            _fullData: [{ type: "scattergl", mode: "lines", visible: true, _length: 60001 }],
            layout: {},
            _fullLayout: { width: 1000, height: 600 },
          };
          {
            const { windowObj, calls, downloads } = makeEnv(gdHugeLines, { withBridge: false });
            const notif = await windowObj.ttExportSvg("test-graph", "tanglegram.svg");
            assert.strictEqual(calls[0].target, gdHugeLines);
            assert.deepStrictEqual(downloads, ["tanglegram.svg"]);
            assert.ok(notif.props.message.includes("rasterized data layer"));
          }

          // 5. Hidden large scattergl trace does not force raster fallback
          const gdHiddenHuge = {
            classList: { contains: (c) => c === "js-plotly-plot" },
            data: [
              { type: "scattergl", mode: "markers", visible: "legendonly", x: [1] },
              { type: "scattergl", mode: "markers", x: [1, 2] },
            ],
            _fullData: [
              { type: "scattergl", mode: "markers", visible: "legendonly", _length: 50000 },
              { type: "scattergl", mode: "markers", visible: true, _length: 2 },
            ],
            layout: {},
            _fullLayout: { width: 600, height: 400 },
          };
          {
            const { windowObj, calls } = makeEnv(gdHiddenHuge);
            const notif = await windowObj.ttExportSvg("test-graph", "clade_frequencies.svg");
            assert.notStrictEqual(calls[0].target, gdHiddenHuge);
            assert.strictEqual(calls[0].target.data[1].type, "scatter");
            assert.ok(!notif.props.message.includes("rasterized"));
          }

          // 6. Native SVG plot (no scattergl) passes live gd with no raster note
          const gdNativeSvg = {
            classList: { contains: (c) => c === "js-plotly-plot" },
            data: [{ type: "scatter", mode: "lines", x: [1, 2], y: [3, 4] }],
            _fullData: [{ type: "scatter", mode: "lines", visible: true, _length: 2 }],
            layout: {},
            _fullLayout: { width: 600, height: 300 },
          };
          {
            const { windowObj, calls } = makeEnv(gdNativeSvg);
            const notif = await windowObj.ttExportSvg("test-graph", "native.svg");
            assert.strictEqual(calls[0].target, gdNativeSvg);
            assert.ok(!notif.props.message.includes("rasterized"));
          }

          // 7. Multi-subplot matched axes + 3D scene camera preserved without mutating live layout
          const liveCam = { eye: { x: 1.8, y: 0.7, z: 1.1 } };
          const gdTreespace = {
            classList: { contains: (c) => c === "js-plotly-plot" },
            data: [
              { type: "scatter3d", mode: "markers", x: [1], y: [2], z: [3] },
              { type: "scattergl", mode: "markers", x: [1], y: [2], xaxis: "x", yaxis: "y" },
              { type: "scattergl", mode: "markers", x: [1], y: [3], xaxis: "x2", yaxis: "y2" },
            ],
            _fullData: [
              { type: "scatter3d", mode: "markers", visible: true, _length: 1 },
              { type: "scattergl", mode: "markers", visible: true, _length: 1 },
              { type: "scattergl", mode: "markers", visible: true, _length: 1 },
            ],
            layout: {
              xaxis: { title: "MDS 1" },
              xaxis2: { matches: "x", title: "MDS 1" },
              scene: { aspectmode: "cube" },
            },
            _fullLayout: {
              width: 1200,
              height: 800,
              xaxis: { range: [-2, 2] },
              xaxis2: { range: [-2, 2], matches: "x" },
              scene: { _scene: { getCamera: () => liveCam } },
            },
          };
          {
            const { windowObj, calls } = makeEnv(gdTreespace);
            await windowObj.ttExportSvg("test-graph", "treespace.svg");
            const { target } = calls[0];
            assert.strictEqual(target.data[0].type, "scatter3d");
            assert.strictEqual(target.data[1].type, "scatter");
            assert.strictEqual(target.data[2].type, "scatter");
            assert.deepStrictEqual(target.layout.xaxis.range, [-2, 2]);
            assert.strictEqual(target.layout.xaxis.autorange, false);
            assert.strictEqual(target.layout.xaxis2.matches, "x");
            assert.strictEqual(target.layout.xaxis2.range, undefined);
            assert.deepStrictEqual(target.layout.scene.camera, liveCam);
            assert.strictEqual(target.layout.scene.aspectmode, "cube");
            assert.strictEqual(gdTreespace.layout.xaxis._touched, undefined);
            assert.strictEqual(gdTreespace.layout.xaxis2._touched, undefined);
            assert.strictEqual(gdTreespace.layout.scene._touched, undefined);
            assert.strictEqual(gdTreespace.layout.scene.camera, undefined);
          }
        })().catch((err) => {
          console.error(err);
          process.exit(1);
        });
        """
    )

    result = subprocess.run(
        ["node", "-e", harness, str(EXPORT_SVG_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
