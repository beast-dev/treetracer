// Client-side SVG export for TreeTracer plots.
//
// Replaces the former server-side ``fig.write_image()`` (Kaleido) path.
// Kaleido v1 drives an external Chrome as a subprocess, and on macOS/Linux
// choreographer launches it via ``sys.executable`` + a pipe wrapper. Inside
// the Briefcase bundle ``sys.executable`` is the TreeTracer app stub, not a
// Python interpreter, so that subprocess re-launched the whole app (a second
// window with an empty grey webview) and Chrome never connected — no file was
// ever written. Same trap the file-picker already documents in ``_helpers.py``
// / ``peartree_view.py``.
//
// Instead we render in the webview that already holds the figure (Plotly.js is
// present) and save the bytes through the existing ``save_download`` pywebview
// bridge — or a normal browser download when running in ``--browser`` dev mode.
window.dash_clientside = window.dash_clientside || {};

(function () {
  // Render scattergl traces as vector SVG scatter when the plot is small
  // enough to export cleanly without stalling the webview or writing huge
  // files; larger plots fall back to the live WebGL canvas embedded in SVG.
  // Markers emit one SVG <path> per point; lines pack into one <path> per
  // trace (~18 * n_tips vertices across a 2-tree tanglegram -> ~3k tips).
  var MAX_VECTOR_MARKERS = 10000;
  var MAX_VECTOR_LINE_VERTICES = 60000;

  function _findGraphDiv(graphId) {
    var root = document.getElementById(graphId);
    if (!root) return null;
    // dcc.Graph renders the live Plotly node as ``.js-plotly-plot``; that is
    // the element Plotly.toImage expects (it carries ``_fullLayout``).
    if (root.classList && root.classList.contains("js-plotly-plot")) return root;
    return root.querySelector(".js-plotly-plot");
  }

  function _tracePointCount(t) {
    if (typeof t._length === "number") return t._length;
    var x = t.x, y = t.y;
    if (x && typeof x.length === "number") return x.length;
    if (y && typeof y.length === "number") return y.length;
    if (x && x._inputArray && typeof x._inputArray.length === "number") return x._inputArray.length;
    if (y && y._inputArray && typeof y._inputArray.length === "number") return y._inputArray.length;
    return 0;
  }

  function _analyzeScatterGl(gd) {
    // Prefer _fullData so Plotly 6 binary-encoded {dtype, bdata} arrays
    // report their decoded _length.
    var traces = (Array.isArray(gd._fullData) && gd._fullData.length)
      ? gd._fullData
      : (gd.data || []);
    var hasScatterGl = false;
    var markers = 0;
    var lineVertices = 0;
    for (var i = 0; i < traces.length; i++) {
      var t = traces[i];
      if (!t || t.type !== "scattergl") continue;
      hasScatterGl = true;
      if (t.visible === false || t.visible === "legendonly") continue;
      var n = _tracePointCount(t);
      if (!n) continue;
      var mode = typeof t.mode === "string" ? t.mode : "lines+markers";
      if (mode.indexOf("markers") !== -1 || mode.indexOf("text") !== -1) markers += n;
      if (mode.indexOf("lines") !== -1) lineVertices += n;
    }
    return {
      hasScatterGl: hasScatterGl,
      markers: markers,
      lineVertices: lineVertices,
    };
  }

  function _buildVectorFigure(gd) {
    var data = (gd.data || []).map(function (t) {
      if (t && t.type === "scattergl") {
        return Object.assign({}, t, { type: "scatter" });
      }
      return t ? Object.assign({}, t) : t;
    });

    var layout = Object.assign({}, gd.layout || {});
    var fl = gd._fullLayout || {};
    var keys = Object.keys(fl);
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      if (/^[xy]axis\d*$/.test(k)) {
        var ax = fl[k];
        if (layout[k]) layout[k] = Object.assign({}, layout[k]);
        if (
          ax && Array.isArray(ax.range) && ax.range.length === 2
          && ax.range[0] != null && ax.range[1] != null
          && !ax.matches
        ) {
          layout[k] = Object.assign({}, layout[k] || {}, {
            range: ax.range.slice(),
            autorange: false,
          });
        }
      } else if (/^scene\d*$/.test(k)) {
        var sc = fl[k];
        if (layout[k]) layout[k] = Object.assign({}, layout[k]);
        var cam = (sc && sc._scene && typeof sc._scene.getCamera === "function")
          ? sc._scene.getCamera()
          : (sc && sc.camera);
        if (cam) {
          layout[k] = Object.assign({}, layout[k] || {}, { camera: cam });
        }
      }
    }

    return {
      data: data,
      layout: layout,
      config: gd._context || {},
    };
  }

  function _svgFromDataUri(uri) {
    // Plotly's ``format:'svg'`` returns "data:image/svg+xml,<encodeURIComponent>".
    var comma = uri.indexOf(",");
    return decodeURIComponent(uri.slice(comma + 1));
  }

  function _utf8ToBase64(str) {
    // save_download base64-decodes then writes raw bytes, so encode UTF-8
    // first (taxon/run labels may contain non-latin1 characters).
    var bytes = new TextEncoder().encode(str);
    var bin = "";
    for (var i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    return btoa(bin);
  }

  function _notif(title, message, color) {
    // Mirrors the dmc.Notification(action="show") the server callbacks used
    // to return into #notifications-container.
    return {
      namespace: "dash_mantine_components",
      type: "Notification",
      props: {
        title: title,
        message: message,
        color: color,
        action: "show",
        autoClose: color === "green" ? 3000 : 6000,
        id: "notif-svg-" + Date.now() + "-" + Math.floor(Math.random() * 1e9),
      },
    };
  }

  // Render the given Dash graph to SVG and save it. Returns a Notification
  // component (for #notifications-container) or dash_clientside.no_update.
  window.ttExportSvg = async function (graphId, filename) {
    var noUpdate = window.dash_clientside.no_update;
    var gd = _findGraphDiv(graphId);
    if (!gd || !window.Plotly) {
      return _notif("Export failed", "Plot is not ready to export yet.", "red");
    }

    var svgText;
    var rasterized = false;
    try {
      // Render at the graph's CURRENT on-screen size so the SVG matches
      // exactly what's displayed (aspect ratio, legend reflow, 3D camera,
      // current zoom). ``_fullLayout.width/height`` is the pixel size Plotly
      // actually drew with; we must pass it explicitly, because toImage
      // otherwise clones the graph and the clone falls back to Plotly's
      // 700x450 default — not the live size. Fixed dimensions were the old
      // bug (a different aspect than the screen); vector SVG needs no size.
      var fl = gd._fullLayout || {};
      var opts = { format: "svg" };
      var w = fl.width || gd.offsetWidth;
      var h = fl.height || gd.offsetHeight;
      if (w) opts.width = w;
      if (h) opts.height = h;
      var stats = _analyzeScatterGl(gd);
      var useVector = stats.hasScatterGl
        && stats.markers <= MAX_VECTOR_MARKERS
        && stats.lineVertices <= MAX_VECTOR_LINE_VERTICES;
      rasterized = stats.hasScatterGl && !useVector;
      var target = useVector ? _buildVectorFigure(gd) : gd;
      var uri = await window.Plotly.toImage(target, opts);
      svgText = _svgFromDataUri(uri);
    } catch (err) {
      return _notif("Export failed", String((err && err.message) || err), "red");
    }

    var rasterNote = rasterized ? " (rasterized data layer — too large for vector)" : "";

    // Desktop (pywebview) path: hand the bytes to Python, which opens a native
    // save dialog and writes the file.
    var api = window.pywebview && window.pywebview.api;
    if (api && api.save_download) {
      var ack;
      try {
        ack = await api.save_download(filename, _utf8ToBase64(svgText));
      } catch (err) {
        return _notif("Export failed", String((err && err.message) || err), "red");
      }
      if (ack && ack.cancelled) return noUpdate; // user dismissed the dialog
      if (ack && ack.error) return _notif("Export failed", ack.error, "red");
      var where = ack && ack.path ? "Saved to " + ack.path : "Saved.";
      return _notif("SVG Exported", where + rasterNote, "green");
    }

    // Dev / browser mode: no bridge, so use a normal anchor download.
    var blob = new Blob([svgText], { type: "image/svg+xml" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 5000);
    return _notif("SVG Exported", filename + rasterNote, "green");
  };
})();
