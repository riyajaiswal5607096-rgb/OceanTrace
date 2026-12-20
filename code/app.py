from flask import Flask, request, render_template_string, redirect, url_for
import os
import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from werkzeug.utils import secure_filename


# ============================================================
# OCEANTRACE
# Explainable Maritime Oil-Spill Investigation Platform
# ============================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "oil_spill_model.pth"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)

UPLOAD_DIR = os.path.join(
    BASE_DIR,
    "uploads"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ============================================================
# MODEL SETUP
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=1,
    classes=1
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model = model.to(device)
model.eval()

print("========================================")
print("          OCEANTRACE STARTING")
print("========================================")
print("Device:", device)
print("Model loaded successfully")


# ============================================================
# DEMONSTRATION AIS DATA
# ============================================================
# IMPORTANT:
# These are synthetic demonstration records.
# They are NOT real vessel accusations.
# ============================================================

AIS_VESSELS = [
    {
        "name": "MV OCEAN STAR",
        "mmsi": "DEMO-001",
        "distance": 8.4,
        "time_gap": 2.1,
        "trajectory": 91,
        "drift": 88,
        "anomaly": 82
    },
    {
        "name": "MV BLUE HORIZON",
        "mmsi": "DEMO-002",
        "distance": 15.7,
        "time_gap": 5.4,
        "trajectory": 78,
        "drift": 73,
        "anomaly": 64
    },
    {
        "name": "MV SEA TRADER",
        "mmsi": "DEMO-003",
        "distance": 24.2,
        "time_gap": 8.7,
        "trajectory": 61,
        "drift": 58,
        "anomaly": 51
    },
    {
        "name": "MV MARINE GLORY",
        "mmsi": "DEMO-004",
        "distance": 31.8,
        "time_gap": 11.2,
        "trajectory": 48,
        "drift": 44,
        "anomaly": 38
    }
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def calculate_iou(predicted, actual):

    predicted = predicted.astype(bool)
    actual = actual.astype(bool)

    intersection = np.logical_and(
        predicted,
        actual
    ).sum()

    union = np.logical_or(
        predicted,
        actual
    ).sum()

    if union == 0:
        return 1.0

    return intersection / union


def analyze_image(image_path):

    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError(
            "Unable to read uploaded image."
        )

    original_height, original_width = image.shape

    resized = cv2.resize(
        image,
        (256, 256)
    )

    normalized = (
        resized.astype(np.float32) / 255.0
    )

    tensor = torch.tensor(
        normalized
    ).unsqueeze(0).unsqueeze(0)

    tensor = tensor.to(device)

    # --------------------------------------------------------
    # AI PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        prediction = model(tensor)

        probability = torch.sigmoid(
            prediction
        )

        probability = (
            probability
            .squeeze()
            .cpu()
            .numpy()
        )

    predicted_mask = (
        probability > 0.5
    ).astype(np.uint8)

    # --------------------------------------------------------
    # SPILL AREA
    # --------------------------------------------------------

    spill_pixels = predicted_mask.sum()
    total_pixels = predicted_mask.size

    spill_percentage = (
        spill_pixels
        /
        total_pixels
        *
        100
    )

    # --------------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------------

    if spill_pixels > 0:

        spill_confidence = (
            probability[predicted_mask == 1].mean()
            *
            100
        )

    else:

        spill_confidence = (
            probability.mean()
            *
            100
        )

    # --------------------------------------------------------
    # CONTOUR / SHAPE
    # --------------------------------------------------------

    contours, _ = cv2.findContours(
        predicted_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    number_of_regions = len(contours)

    if contours:

        largest_contour = max(
            contours,
            key=cv2.contourArea
        )

        area = cv2.contourArea(
            largest_contour
        )

        perimeter = cv2.arcLength(
            largest_contour,
            True
        )

        if perimeter > 0:

            circularity = (
                4
                *
                np.pi
                *
                area
                /
                (perimeter ** 2)
            )

        else:

            circularity = 0

        if circularity < 0.35:

            shape = "Irregular / Elongated"

        elif circularity < 0.65:

            shape = "Moderately Irregular"

        else:

            shape = "Compact"

    else:

        shape = "No significant region"

    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    if spill_percentage >= 15:

        status = "HIGH PROBABILITY SPILL"

    elif spill_percentage >= 5:

        status = "POTENTIAL SPILL"

    else:

        status = "LOW SIGNAL / REVIEW"

    # --------------------------------------------------------
    # SAVE MASK
    # --------------------------------------------------------

    mask_filename = "latest_prediction.png"

    mask_path = os.path.join(
        OUTPUT_DIR,
        mask_filename
    )

    mask_visual = (
        predicted_mask * 255
    ).astype(np.uint8)

    cv2.imwrite(
        mask_path,
        mask_visual
    )

    # --------------------------------------------------------
    # SAVE OVERLAY
    # --------------------------------------------------------

    overlay = cv2.cvtColor(
        resized,
        cv2.COLOR_GRAY2BGR
    )

    overlay[
        predicted_mask == 1
    ] = [0, 220, 200]

    overlay_filename = "latest_overlay.png"

    overlay_path = os.path.join(
        OUTPUT_DIR,
        overlay_filename
    )

    cv2.imwrite(
        overlay_path,
        overlay
    )

    return {
        "spill_percentage": round(
            spill_percentage,
            2
        ),
        "confidence": round(
            spill_confidence,
            2
        ),
        "shape": shape,
        "regions": number_of_regions,
        "status": status,
        "width": original_width,
        "height": original_height,
        "mask_file": mask_filename,
        "overlay_file": overlay_filename
    }


def calculate_vessel_scores():

    results = []

    for vessel in AIS_VESSELS:

        # Distance score:
        # closer vessel = higher compatibility

        distance_score = max(
            0,
            100 - vessel["distance"] * 2
        )

        # Time score:
        # smaller time gap = higher compatibility

        time_score = max(
            0,
            100 - vessel["time_gap"] * 5
        )

        trajectory_score = vessel[
            "trajectory"
        ]

        drift_score = vessel[
            "drift"
        ]

        anomaly_score = vessel[
            "anomaly"
        ]

        # ----------------------------------------------------
        # EXPLAINABLE EVIDENCE FUSION
        # ----------------------------------------------------

        final_score = (
            distance_score * 0.25
            +
            time_score * 0.20
            +
            trajectory_score * 0.20
            +
            drift_score * 0.20
            +
            anomaly_score * 0.15
        )

        final_score = round(
            final_score,
            1
        )

        results.append({
            "name": vessel["name"],
            "mmsi": vessel["mmsi"],
            "distance": vessel["distance"],
            "time_gap": vessel["time_gap"],
            "trajectory": trajectory_score,
            "drift": drift_score,
            "anomaly": anomaly_score,
            "score": final_score
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    for index, vessel in enumerate(
        results,
        start=1
    ):
        vessel["rank"] = index

    return results


# ============================================================
# HTML
# ============================================================

HTML = """

<!DOCTYPE html>

<html>

<head>

<meta charset="UTF-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1.0">

<title>OceanTrace</title>

<style>

* {
    box-sizing: border-box;
}

body {

    margin: 0;

    font-family:
        Arial,
        Helvetica,
        sans-serif;

    background:
        #071A2B;

    color:
        #EAF7FA;
}

.container {

    display: flex;

    min-height: 100vh;
}


/* ==========================================================
   SIDEBAR
   ========================================================== */

.sidebar {

    width: 245px;

    background:
        #061421;

    border-right:
        1px solid #183548;

    padding:
        25px 18px;

    position: fixed;

    top: 0;
    bottom: 0;
    left: 0;
}

.logo {

    font-size: 25px;

    font-weight: bold;

    color:
        #20D6C7;

    margin-bottom: 5px;
}

.tagline {

    color:
        #7FA4B5;

    font-size: 11px;

    letter-spacing: 2px;

    margin-bottom: 35px;
}

.nav {

    color:
        #8EA9B7;

    padding:
        12px 13px;

    margin-bottom: 6px;

    border-radius: 7px;

    font-size: 14px;
}

.nav.active {

    background:
        #0D2638;

    color:
        #20D6C7;
}


/* ==========================================================
   MAIN
   ========================================================== */

.main {

    margin-left:
        245px;

    width:
        calc(100% - 245px);

    padding:
        30px;
}

.header {

    display: flex;

    justify-content:
        space-between;

    align-items:
        center;

    margin-bottom:
        25px;
}

.title {

    font-size:
        28px;

    font-weight:
        bold;
}

.subtitle {

    color:
        #8FAFBD;

    margin-top:
        7px;

    font-size:
        13px;
}

.demo {

    padding:
        9px 14px;

    border:
        1px solid #8B6B22;

    color:
        #F4C95D;

    border-radius:
        20px;

    font-size:
        11px;

    background:
        #1A180E;
}


/* ==========================================================
   FLOW
   ========================================================== */

.flow {

    display:
        flex;

    align-items:
        center;

    gap:
        8px;

    margin-bottom:
        25px;

    flex-wrap:
        wrap;
}

.flow-step {

    background:
        #0D2638;

    border:
        1px solid #19445A;

    padding:
        10px 15px;

    border-radius:
        7px;

    font-size:
        12px;

    color:
        #BBD4DE;
}

.flow-step.active {

    border-color:
        #20D6C7;

    color:
        #20D6C7;
}

.arrow {

    color:
        #4B7284;
}


/* ==========================================================
   CARDS
   ========================================================== */

.grid {

    display:
        grid;

    grid-template-columns:
        repeat(4, 1fr);

    gap:
        15px;

    margin-bottom:
        18px;
}

.card {

    background:
        #0D2638;

    border:
        1px solid #183E51;

    border-radius:
        10px;

    padding:
        20px;
}

.card-title {

    color:
        #7FA4B5;

    font-size:
        11px;

    text-transform:
        uppercase;

    letter-spacing:
        1px;

    margin-bottom:
        10px;
}

.metric {

    font-size:
        25px;

    font-weight:
        bold;

    color:
        #20D6C7;
}

.metric-small {

    font-size:
        12px;

    color:
        #91ACB8;

    margin-top:
        5px;
}


/* ==========================================================
   PANELS
   ========================================================== */

.two {

    display:
        grid;

    grid-template-columns:
        1.4fr 1fr;

    gap:
        18px;

    margin-bottom:
        18px;
}

.panel {

    background:
        #0D2638;

    border:
        1px solid #183E51;

    border-radius:
        10px;

    padding:
        20px;
}

.panel h2 {

    margin-top:
        0;

    font-size:
        17px;
}

.panel-description {

    color:
        #7FA4B5;

    font-size:
        12px;

    margin-bottom:
        18px;
}


/* ==========================================================
   UPLOAD
   ========================================================== */

.upload-box {

    border:
        1px dashed #2A647A;

    border-radius:
        9px;

    padding:
        30px;

    text-align:
        center;

    background:
        #091E2D;

    margin-bottom:
        15px;
}

input[type=file] {

    color:
        #AFC8D2;

    margin-bottom:
        15px;
}

button {

    background:
        #20D6C7;

    border:
        none;

    padding:
        11px 20px;

    border-radius:
        6px;

    color:
        #04141E;

    font-weight:
        bold;

    cursor:
        pointer;
}


/* ==========================================================
   TABLE
   ========================================================== */

table {

    width:
        100%;

    border-collapse:
        collapse;

    font-size:
        12px;
}

th {

    color:
        #7599A9;

    text-align:
        left;

    padding:
        10px;

    border-bottom:
        1px solid #234657;
}

td {

    padding:
        11px 10px;

    border-bottom:
        1px solid #173747;
}

.rank {

    color:
        #20D6C7;

    font-weight:
        bold;
}

.score {

    color:
        #F4C95D;

    font-weight:
        bold;
}


/* ==========================================================
   SYNTHETIC AIS DEMO BADGE
   ========================================================== */

.demo-badge {

    display:
        inline-block;

    margin-top:
        10px;

    padding:
        7px 12px;

    border:
        1px solid #D99A00;

    border-radius:
        6px;

    color:
        #FFC43D;

    background:
        rgba(217, 154, 0, 0.10);

    font-size:
        11px;

    font-weight:
        700;

    letter-spacing:
        0.8px;
}


/* ==========================================================
   EVIDENCE
   ========================================================== */

.evidence {

    display:
        grid;

    grid-template-columns:
        repeat(5, 1fr);

    gap:
        10px;
}

.evidence-card {

    background:
        #091E2D;

    border:
        1px solid #173D4D;

    padding:
        13px;

    border-radius:
        7px;
}

.evidence-name {

    font-size:
        10px;

    color:
        #789AAA;

    margin-bottom:
        8px;
}

.evidence-value {

    font-size:
        19px;

    font-weight:
        bold;

    color:
        #20D6C7;
}


/* ==========================================================
   ORIGIN
   ========================================================== */

.origin {

    display:
        grid;

    grid-template-columns:
        1fr 1fr 1fr;

    gap:
        12px;
}

.origin-box {

    background:
        #091E2D;

    padding:
        17px;

    border-radius:
        8px;

    border:
        1px solid #173D4D;
}

.origin-label {

    color:
        #789AAA;

    font-size:
        10px;

    text-transform:
        uppercase;

    margin-bottom:
        8px;
}

.origin-value {

    font-size:
        15px;

    font-weight:
        bold;

    color:
        #DCEFF3;
}


/* ==========================================================
   ALERT
   ========================================================== */

.alert {

    background:
        #241B0A;

    border:
        1px solid #7E6424;

    color:
        #F4D276;

    padding:
        12px 15px;

    border-radius:
        7px;

    font-size:
        12px;

    margin-top:
        15px;
}


/* ==========================================================
   FOOTER
   ========================================================== */

.footer {

    color:
        #668796;

    font-size:
        10px;

    text-align:
        center;

    margin-top:
        30px;

    padding-bottom:
        20px;
}


/* ==========================================================
   RESPONSIVE
   ========================================================== */

@media(max-width: 1000px) {

    .sidebar {

        width:
            190px;
    }

    .main {

        margin-left:
            190px;

        width:
            calc(100% - 190px);
    }

    .grid {

        grid-template-columns:
            repeat(2, 1fr);
    }

    .two {

        grid-template-columns:
            1fr;
    }

}

</style>

</head>


<body>

<div class="container">


<!-- ========================================================
     SIDEBAR
     ======================================================== -->

<div class="sidebar">

    <div class="logo">
        OCEANTRACE
    </div>

    <div class="tagline">
        DETECT • TRACE • EXPLAIN
    </div>

    <div class="nav active">
        ◉ Investigation Overview
    </div>

    <div class="nav">
        ◌ Incidents
    </div>

    <div class="nav">
        ◌ Satellite Detection
    </div>

    <div class="nav">
        ◌ Drift Analysis
    </div>

    <div class="nav">
        ◌ AIS Correlation
    </div>

    <div class="nav">
        ◌ Vessel Ranking
    </div>

    <div class="nav">
        ◌ Evidence
    </div>

    <div class="nav">
        ◌ Reports
    </div>

</div>


<!-- ========================================================
     MAIN
     ======================================================== -->

<div class="main">


<div class="header">

    <div>

        <div class="title">
            Maritime Oil-Spill Investigation
        </div>

        <div class="subtitle">
            Explainable satellite detection, drift reconstruction
            and vessel correlation
        </div>

    </div>

    <div class="demo">
        PROTOTYPE / DEMONSTRATION
    </div>

</div>


<!-- ========================================================
     FLOW
     ======================================================== -->

<div class="flow">

    <div class="flow-step active">
        SATELLITE
    </div>

    <div class="arrow">→</div>

    <div class="flow-step active">
        DETECT
    </div>

    <div class="arrow">→</div>

    <div class="flow-step">
        CHARACTERIZE
    </div>

    <div class="arrow">→</div>

    <div class="flow-step">
        TRACE
    </div>

    <div class="arrow">→</div>

    <div class="flow-step">
        AIS
    </div>

    <div class="arrow">→</div>

    <div class="flow-step">
        EVIDENCE
    </div>

    <div class="arrow">→</div>

    <div class="flow-step active">
        PRIORITIZE
    </div>

</div>


{% if not result %}

<!-- ========================================================
     INITIAL SCREEN
     ======================================================== -->

<div class="panel">

    <h2>
        Start New Investigation
    </h2>

    <div class="panel-description">

        Upload a Sentinel-1 / SAR-style grayscale satellite
        image to run the OceanTrace AI spill-detection pipeline.

    </div>

    <div class="upload-box">

        <form
            action="/analyze"
            method="POST"
            enctype="multipart/form-data"
        >

            <input
                type="file"
                name="satellite_image"
                accept=".png,.jpg,.jpeg,.tif,.tiff"
                required
            >

            <br>

            <button type="submit">
                RUN OCEANTRACE ANALYSIS
            </button>

        </form>

    </div>

    <div class="alert">

        Prototype note:
        Satellite detection uses the trained OceanTrace
        segmentation model. Drift and AIS attribution sections
        are demonstration outputs unless connected to live data.

    </div>

</div>


{% else %}


<!-- ========================================================
     METRICS
     ======================================================== -->

<div class="grid">

    <div class="card">

        <div class="card-title">
            Detection Status
        </div>

        <div class="metric">
            {{ result.status }}
        </div>

        <div class="metric-small">
            AI segmentation result
        </div>

    </div>


    <div class="card">

        <div class="card-title">
            Estimated Spill Area
        </div>

        <div class="metric">
            {{ result.spill_percentage }}%
        </div>

        <div class="metric-small">
            Predicted image coverage
        </div>

    </div>


    <div class="card">

        <div class="card-title">
            Detection Confidence
        </div>

        <div class="metric">
            {{ result.confidence }}%
        </div>

        <div class="metric-small">
            Mean model probability
        </div>

    </div>


    <div class="card">

        <div class="card-title">
            Spill Regions
        </div>

        <div class="metric">
            {{ result.regions }}
        </div>

        <div class="metric-small">
            Detected connected regions
        </div>

    </div>

</div>


<!-- ========================================================
     DETECTION + CHARACTERIZATION
     ======================================================== -->

<div class="two">


<div class="panel">

    <h2>
        Satellite Detection
    </h2>

    <div class="panel-description">

        AI-generated segmentation of potential oil-contaminated
        regions.

    </div>

    <div style="
        background:#061421;
        padding:20px;
        border-radius:8px;
        text-align:center;
    ">

        <img
            src="/outputs/latest_overlay.png"
            style="
                max-width:100%;
                max-height:350px;
                border-radius:6px;
            "
        >

    </div>

</div>


<div class="panel">

    <h2>
        Spill Characterization
    </h2>

    <div class="origin">

        <div class="origin-box">

            <div class="origin-label">
                Shape
            </div>

            <div class="origin-value">
                {{ result.shape }}
            </div>

        </div>


        <div class="origin-box">

            <div class="origin-label">
                Image Width
            </div>

            <div class="origin-value">
                {{ result.width }} px
            </div>

        </div>


        <div class="origin-box">

            <div class="origin-label">
                Image Height
            </div>

            <div class="origin-value">
                {{ result.height }} px
            </div>

        </div>

    </div>


    <div class="alert">

        Detection output represents a potential oil spill.
        SAR dark regions can have non-oil look-alikes and
        require investigator validation.

    </div>

</div>

</div>


<!-- ========================================================
     DRIFT RECONSTRUCTION
     ======================================================== -->

<div class="panel">

    <h2>
        Drift Reconstruction
    </h2>

    <div class="panel-description">

        Backward drift estimates the probable region and time
        from which the detected slick may have originated.
        Forward drift indicates potential future spread.

    </div>

    <div class="origin">

        <div class="origin-box">

            <div class="origin-label">
                Backward Hindcast
            </div>

            <div class="origin-value">
                Probable Origin Zone
            </div>

        </div>

        <div class="origin-box">

            <div class="origin-label">
                Estimated Time
            </div>

            <div class="origin-value">
                Investigation Window
            </div>

        </div>

        <div class="origin-box">

            <div class="origin-label">
                Forward Forecast
            </div>

            <div class="origin-value">
                Future Spread Zone
            </div>

        </div>

    </div>

    <div class="alert">

        DEMONSTRATION:
        Drift output is currently represented as a prototype
        investigation layer. Live ocean-current, wind and
        meteorological feeds are not connected in this MVP.

    </div>

</div>


<br>


<!-- ========================================================
     AIS CORRELATION
     ======================================================== -->

<div class="panel">

    <h2>
        AIS Correlation & Candidate Filtering
    </h2>

    <div class="panel-description">

        Demonstration AIS candidates filtered around the
        probable origin window using spatial, temporal and
        trajectory compatibility.

        <br>

        <span class="demo-badge">
            SYNTHETIC AIS — PROTOTYPE DEMONSTRATION
        </span>

    </div>


    <table>

        <thead>

        <tr>

            <th>
                Rank
            </th>

            <th>
                Vessel
            </th>

            <th>
                MMSI
            </th>

            <th>
                Distance
            </th>

            <th>
                Time Gap
            </th>

            <th>
                Trajectory
            </th>

            <th>
                Drift
            </th>

            <th>
                Anomaly
            </th>

            <th>
                Evidence Score
            </th>

        </tr>

        </thead>


        <tbody>

        {% for vessel in vessels %}

        <tr>

            <td class="rank">
                #{{ vessel.rank }}
            </td>

            <td>
                {{ vessel.name }}
            </td>

            <td>
                {{ vessel.mmsi }}
            </td>

            <td>
                {{ vessel.distance }} km
            </td>

            <td>
                {{ vessel.time_gap }} h
            </td>

            <td>
                {{ vessel.trajectory }}
            </td>

            <td>
                {{ vessel.drift }}
            </td>

            <td>
                {{ vessel.anomaly }}
            </td>

            <td class="score">
                {{ vessel.score }}
            </td>

        </tr>

        {% endfor %}

        </tbody>

    </table>

</div>


<br>


<!-- ========================================================
     EVIDENCE FUSION
     ======================================================== -->

<div class="panel">

    <h2>
        Explainable Evidence Fusion
    </h2>

    <div class="panel-description">

        The vessel ranking combines multiple transparent
        signals instead of relying on a single indicator.

    </div>


    <div class="evidence">


        <div class="evidence-card">

            <div class="evidence-name">
                SPATIAL COMPATIBILITY
            </div>

            <div class="evidence-value">
                25%
            </div>

        </div>


        <div class="evidence-card">

            <div class="evidence-name">
                TEMPORAL COMPATIBILITY
            </div>

            <div class="evidence-value">
                20%
            </div>

        </div>


        <div class="evidence-card">

            <div class="evidence-name">
                TRAJECTORY
            </div>

            <div class="evidence-value">
                20%
            </div>

        </div>


        <div class="evidence-card">

            <div class="evidence-name">
                DRIFT CONSISTENCY
            </div>

            <div class="evidence-value">
                20%
            </div>

        </div>


        <div class="evidence-card">

            <div class="evidence-name">
                AIS ANOMALY
            </div>

            <div class="evidence-value">
                15%
            </div>

        </div>

    </div>

</div>


<br>


<!-- ========================================================
     TOP VESSEL EXPLANATION
     ======================================================== -->

<div class="panel">

    <h2>
        Why Ranked #1?
    </h2>

    <div class="panel-description">

        The highest-ranked candidate has the strongest combined
        compatibility across the available evidence signals.

    </div>


    {% if vessels %}

    {% set top = vessels[0] %}

    <div class="origin">

        <div class="origin-box">

            <div class="origin-label">
                Candidate
            </div>

            <div class="origin-value">
                {{ top.name }}
            </div>

        </div>


        <div class="origin-box">

            <div class="origin-label">
                Evidence Score
            </div>

            <div class="origin-value">
                {{ top.score }} / 100
            </div>

        </div>


        <div class="origin-box">

            <div class="origin-label">
                Priority
            </div>

            <div class="origin-value">
                Investigation Priority #1
            </div>

        </div>

    </div>


    <div class="alert">

        IMPORTANT:
        A high ranking means stronger compatibility with the
        detected event. It does NOT establish legal responsibility
        or prove that this vessel caused the spill.

    </div>

    {% endif %}

</div>


<br>


<!-- ========================================================
     INVESTIGATION SUMMARY
     ======================================================== -->

<div class="panel">

    <h2>
        Investigation Summary
    </h2>

    <div class="panel-description">

        OceanTrace converts a satellite observation into a
        structured investigation workflow.

    </div>


    <div class="origin">

        <div class="origin-box">

            <div class="origin-label">
                01 — Detect
            </div>

            <div class="origin-value">
                Potential spill detected using AI segmentation.
            </div>

        </div>


        <div class="origin-box">

            <div class="origin-label">
                02 — Trace
            </div>

            <div class="origin-value">
                Probable origin reconstructed using drift analysis.
            </div>

        </div>


        <div class="origin-box">

            <div class="origin-label">
                03 — Explain
            </div>

            <div class="origin-value">
                Evidence signals explain vessel compatibility.
            </div>

        </div>

    </div>


    <br>


    <div class="origin">

        <div class="origin-box">

            <div class="origin-label">
                04 — Prioritize
            </div>

            <div class="origin-value">
                Candidate vessels ranked for investigation.
            </div>

        </div>


        <div class="origin-box">

            <div class="origin-label">
                AI Model
            </div>

            <div class="origin-value">
                U-Net + ResNet18
            </div>

        </div>


        <div class="origin-box">

            <div class="origin-label">
                Validation Baseline
            </div>

            <div class="origin-value">
                Mean IoU 0.5678
            </div>

        </div>

    </div>

</div>


<br>


<a href="/" style="
    text-decoration:none;
">

<button>
    ← NEW INVESTIGATION
</button>

</a>


{% endif %}


<div class="footer">

    OceanTrace — Explainable Maritime Oil-Spill Investigation
    Platform • SIH 2026 Prototype

    <br><br>

    Investigator-support system only.
    Synthetic AIS data is used for demonstration.

</div>


</div>

</div>

</body>

</html>

"""


# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def home():

    return render_template_string(
        HTML,
        result=None,
        vessels=[]
    )


@app.route("/analyze", methods=["POST"])
def analyze():

    if "satellite_image" not in request.files:

        return redirect(
            url_for("home")
        )

    file = request.files[
        "satellite_image"
    ]

    if file.filename == "":

        return redirect(
            url_for("home")
        )

    filename = secure_filename(
        file.filename
    )

    image_path = os.path.join(
        UPLOAD_DIR,
        filename
    )

    file.save(
        image_path
    )

    try:

        result = analyze_image(
            image_path
        )

        vessels = calculate_vessel_scores()

        return render_template_string(
            HTML,
            result=result,
            vessels=vessels
        )

    except Exception as e:

        return f"""
        <h2>OceanTrace Error</h2>

        <p>{str(e)}</p>

        <p>
        Please check that the uploaded file is a valid
        grayscale/SAR-style satellite image.
        </p>
        """


@app.route("/outputs/<filename>")
def outputs(filename):

    from flask import send_from_directory

    return send_from_directory(
        OUTPUT_DIR,
        filename
    )


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    print()
    print("========================================")
    print("        OCEANTRACE IS READY")
    print("========================================")
    print()
    print("Open this in your browser:")
    print("http://127.0.0.1:5000")
    print()
    print("Press CTRL+C to stop the server.")
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )