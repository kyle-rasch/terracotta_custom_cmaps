import os
import rasterio
import pathlib

os.environ.setdefault("TC_EXTRA_CMAP_FOLDER", "/opt/terracotta/cmaps")

try:
    # Locate where rasterio was installed
    rio_pkg = pathlib.Path(rasterio.__file__).parent

    proj_dir = rio_pkg / "proj_data"
    gdal_dir = rio_pkg / "gdal_data"

    if proj_dir.is_dir():
        os.environ.setdefault("PROJ_LIB", str(proj_dir))
    if gdal_dir.is_dir():
        os.environ.setdefault("GDAL_DATA", str(gdal_dir))

    os.environ.setdefault("PROJ_NETWORK", "ON")
except Exception as e:
    # fallback - rely on GDAL defaults
    print("Warning: could not set PROJ/GDAL env vars:", e)
    pass

import base64, io, sys, urllib.parse
from typing import List, Tuple
from terracotta.server.app import app  # Terracotta's Flask app (WSGI)

import json, traceback
from typing import Any, Dict

WEBMERCATOR_MAX_LAT = 85.0511287798066

# --- Patch Mercantile to clamp latitudes ---
import mercantile

_orig_tile = mercantile.tile


def _safe_tile(lng, lat, zoom):
    """Clamp latitude before passing to mercantile.tile"""
    lat = max(min(lat, WEBMERCATOR_MAX_LAT), -WEBMERCATOR_MAX_LAT)
    return _orig_tile(lng, lat, zoom)


mercantile.tile = _safe_tile
# ------------------------------------------


def clamp_bounds(bounds):
    """Clamp latitudes to WebMercator valid range."""
    west, south, east, north = bounds
    south = max(south, -WEBMERCATOR_MAX_LAT)
    north = min(north, WEBMERCATOR_MAX_LAT)
    return (west, south, east, north)


def handle_point_query(event):
    """Handle point query requests to get pixel values at coordinates."""
    try:
        params = event.get("queryStringParameters", {}) or {}

        # Validate required coordinates
        if "lon" not in params or "lat" not in params:
            raise ValueError("Missing required parameters: lon and lat")

        try:
            lon = float(params["lon"])
            lat = float(params["lat"])
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid coordinate values: lon={params.get('lon')}, lat={params.get('lat')}"
            )

        print(f"Input coordinates: lon={lon}, lat={lat}")

        # Get dataset parameters from query string (matching singleband pattern)
        variable = params.get("variable")
        stat = params.get("stat")
        period = params.get("period")

        # Get driver and find specific dataset
        from terracotta import get_driver

        drv = get_driver(
            os.environ["TC_DRIVER_PATH"], provider=os.environ["TC_DRIVER_PROVIDER"]
        )

        if variable and stat and period:
            # Query specific dataset by keys - same as singleband tiles
            try:
                # Get datasets matching these keys
                datasets = drv.get_datasets(
                    where={"variable": variable, "stat": stat, "period": period}
                )

                if not datasets:
                    raise ValueError(
                        f"No dataset found for variable={variable}, stat={stat}, period={period}"
                    )

    
            # Get the first matching dataset
                (key_tuple, meta) = next(iter(datasets.items()))

                # Handle different meta formats
                if isinstance(meta, dict):
                    dataset_path = meta["path"]
                elif isinstance(meta, str):
                    dataset_path = meta  # meta is the path directly
                else:
                    raise ValueError(f"Unexpected meta type: {type(meta)}")

                print(f"Found dataset: {key_tuple} -> {dataset_path}")

            except Exception as e:
                raise ValueError(
                    f"Dataset not found for keys ({variable}, {stat}, {period}): {e}"
                )
        else:
            # Fallback to first available dataset if no specific keys provided
            datasets = drv.get_datasets(limit=1)
            if not datasets:
                raise ValueError("No datasets found in Terracotta database")
            (key_tuple, meta) = next(iter(datasets.items()))

            # Handle different meta formats
            if isinstance(meta, dict):
                dataset_path = meta["path"]
            elif isinstance(meta, str):
                dataset_path = meta  # meta is the path directly
            else:
                raise ValueError(f"Unexpected meta type: {type(meta)}")

            print(f"Using fallback dataset: {key_tuple}")

        # Read pixel value at the given coordinates
        with rasterio.open(dataset_path) as src:
            print(f"Raster CRS: {src.crs}")
            print(f"Raster bounds: {src.bounds}")
            print(f"Raster shape: {src.height} x {src.width}")

            # Transform coordinates if raster is not in WGS84
            if src.crs != "EPSG:4326":
                from rasterio.warp import transform

                # Transform from WGS84 (lon/lat) to raster CRS
                xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
                x, y = xs[0], ys[0]
                print(f"Transformed coordinates: x={x}, y={y}")
            else:
                x, y = lon, lat
                print(f"Using original coordinates: x={x}, y={y}")

            # Convert transformed coordinates to pixel coordinates
            try:
                row, col = src.index(x, y)
                print(f"Pixel coordinates: row={row}, col={col}")

                # Check if coordinates are within bounds
                if 0 <= row < src.height and 0 <= col < src.width:
                    # Read the pixel value
                    data = src.read(1)  # Read first band
                    value = float(data[row, col])
                    print(f"Value at pixel: {value}")

                    # Handle NoData values
                    if src.nodata is not None and value == src.nodata:
                        print(f"NoData value encountered: {value}")
                        value = None
                else:
                    print("Coordinates outside raster bounds")
                    value = None  # Out of bounds

            except Exception as e:
                print(f"Error reading pixel value: {e}")
                value = None

        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "Content-Type",
                "Access-Control-Allow-Methods": "GET, OPTIONS",
            },
            "body": json.dumps(
                {
                    "lon": lon,
                    "lat": lat,
                    "value": value,
                    "dataset": str(key_tuple),
                    "dataset_path": dataset_path,
                }
            ),
        }

    except Exception as e:
        return {
            "statusCode": 400,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*",
            },
            "body": json.dumps({"error": str(e), "trace": traceback.format_exc()}),
        }


def proj_diag(event: Dict[str, Any], context: Any):
    """
    Returns GDAL/PROJ paths & versions, and checks whether 3857->4326 bounds clamp to +/-85.0511.
    Also tests opening one dataset path from your Terracotta catalog if available.
    """
    info: Dict[str, Any] = {"ok": False, "env": {}}
    try:
        # Report env and versions
        info["env"]["PROJ_LIB"] = os.environ.get("PROJ_LIB")
        info["env"]["GDAL_DATA"] = os.environ.get("GDAL_DATA")
        info["env"]["PROJ_NETWORK"] = os.environ.get("PROJ_NETWORK")

        import rasterio
        from rasterio.warp import transform_bounds

        info["versions"] = {
            "rasterio": getattr(rasterio, "__version__", "?"),
            "gdal": getattr(rasterio, "__gdal_version__", "?"),
            "proj": getattr(rasterio, "__proj_version__", "?"),
        }
        # Extent of Web Mercator in meters:
        merc = (
            -20037508.342789244,
            -20037508.342789244,
            20037508.342789244,
            20037508.342789244,
        )

        # Clamp transformed bounds
        wgs84_bounds = clamp_bounds(transform_bounds(3857, 4326, *merc, densify_pts=2))

        info["transform_bounds_3857_to_4326"] = {
            "west": wgs84_bounds[0],
            "south": wgs84_bounds[1],
            "east": wgs84_bounds[2],
            "north": wgs84_bounds[3],
        }
        info["clamp_is_ok"] = abs(wgs84_bounds[1] + 85.05112878) < 1e-3 and abs(
            wgs84_bounds[3] - 85.05112878
        ) < 1e-3

        # Probe a raster from Terracotta DB
        try:
            from terracotta import get_driver

            drv = get_driver(
                os.environ["TC_DRIVER_PATH"], provider=os.environ["TC_DRIVER_PROVIDER"]
            )
            datasets = drv.get_datasets(limit=1)
            if datasets:
                (key_tuple, meta) = next(iter(datasets.items()))
                path = meta["path"]
                info["sample_dataset"] = {"keys": key_tuple, "path": path}
                with rasterio.Env():
                    with rasterio.open(path) as src:
                        info["raster"] = {
                            "crs": str(src.crs),
                            "bounds_3857": clamp_bounds(
                                [
                                    src.bounds.left,
                                    src.bounds.bottom,
                                    src.bounds.right,
                                    src.bounds.top,
                                ]
                            ),
                        }
                        # Transform raster bounds to WGS84, then clamp
                        rb = info["raster"]["bounds_3857"]
                        rb_wgs84 = clamp_bounds(
                            transform_bounds(src.crs, "EPSG:4326", *rb, densify_pts=0)
                        )
                        info["raster"]["bounds_4326"] = rb_wgs84
                        info["raster"]["bounds_4326_clamp_ok"] = (
                            abs(rb_wgs84[1] + 85.05112878) <= 1e-3
                            and abs(rb_wgs84[3] - 85.05112878) <= 1e-3
                        )
        except Exception as e:
            info["terracotta_probe_error"] = f"{type(e).__name__}: {e}"

        info["ok"] = True
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(info),
        }
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
        info["trace"] = traceback.format_exc()
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(info),
        }


_TEXT_TYPES = ("text/", "application/json", "application/javascript", "application/xml")


def _is_binary(content_type: str) -> bool:
    if not content_type:
        return True  # default to binary (safer for images)
    ct = content_type.lower()
    return not ct.startswith(_TEXT_TYPES)


def _qs_from_event(event) -> str:
    if event.get("rawQueryString"):
        return event["rawQueryString"]
    qsp = event.get("queryStringParameters") or {}
    mv = event.get("multiValueQueryStringParameters") or {}
    if mv:
        pairs = []
        for k, vals in mv.items():
            for v in (vals or []):
                pairs.append((k, v))
        return urllib.parse.urlencode(pairs, doseq=True)
    return urllib.parse.urlencode(qsp, doseq=True)


def _path_from_event(event) -> str:
    return urllib.parse.unquote(event.get("rawPath") or event.get("path") or "/")


def _headers_lower(event) -> dict:
    hdrs = event.get("headers") or {}
    return {(k.lower() if isinstance(k, str) else k): v for k, v in hdrs.items()}


def _make_environ(event) -> dict:
    headers = _headers_lower(event)
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        body_bytes = base64.b64decode(body)
    else:
        body_bytes = body.encode("utf-8")

    environ = {
        "REQUEST_METHOD": event.get("httpMethod", "GET"),
        "SCRIPT_NAME": "",
        "PATH_INFO": _path_from_event(event),
        "QUERY_STRING": _qs_from_event(event),
        "SERVER_NAME": "lambda",
        "SERVER_PORT": headers.get("x-forwarded-port", "443"),
        "SERVER_PROTOCOL": "HTTP/1.1",
        "wsgi.version": (1, 0),
        "wsgi.url_scheme": headers.get("x-forwarded-proto", "https"),
        "wsgi.input": io.BytesIO(body_bytes),
        "wsgi.errors": sys.stderr,
        "wsgi.multithread": False,
        "wsgi.multiprocess": False,
        "wsgi.run_once": True,
        "CONTENT_TYPE": headers.get("content-type", ""),
        "CONTENT_LENGTH": str(len(body_bytes)),
    }
    for k, v in headers.items():
        if k in ("content-type", "content-length"):
            continue
        hk = "HTTP_" + k.upper().replace("-", "_")
        environ[hk] = v
    return environ


def lambda_handler(event, context):
    # Check if this is a point query request
    path = _path_from_event(event)

    if path.startswith("/point-query"):
        return handle_point_query(event)
    elif path.startswith("/proj-diag"):
        return proj_diag(event, context)

    # Handle regular Terracotta requests through WSGI
    environ = _make_environ(event)
    status_headers = {"status": "500 INTERNAL SERVER ERROR", "headers": []}

    def start_response(status: str, headers: List[Tuple[str, str]], exc_info=None):
        status_headers["status"] = status
        status_headers["headers"] = headers

    result_iter = app(environ, start_response)
    body_bytes = b"".join(result_iter)
    try:
        result_iter.close()
    except Exception:
        pass

    status_code = int(status_headers["status"].split()[0])
    headers_out = {}
    for k, v in status_headers["headers"]:
        if k in headers_out:
            headers_out[k] = headers_out[k] + ", " + v
        else:
            headers_out[k] = v

    headers_out["Access-Control-Allow-Origin"] = (
        "*"  # or "https://app.dev.planette.ai" for security
    )
    headers_out["Access-Control-Allow-Methods"] = "GET, OPTIONS"
    headers_out["Access-Control-Allow-Headers"] = "Content-Type, Authorization"

    content_type = headers_out.get("Content-Type", headers_out.get("content-type", ""))
    binary = _is_binary(content_type)

    if binary:
        body = base64.b64encode(body_bytes).decode("ascii")
    else:
        body = body_bytes.decode("utf-8", errors="replace")

    return {
        "statusCode": status_code,
        "headers": headers_out,
        "body": body,
        "isBase64Encoded": binary,
    }
