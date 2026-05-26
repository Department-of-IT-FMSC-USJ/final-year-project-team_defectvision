import streamlit as st
import cv2
import numpy as np
import csv
import os
from datetime import datetime
import joblib
import pandas as pd
from core.compare import compare_images
from pdf_utils import pdf_to_image
from layout_segmentation import extract_labels_from_layout
from core.label_detector import detect_and_correct_label
from core.alignment import (
    orb_homography_align,
    visualize_orb_matches
)
import tempfile


# ==========================================================
# PAGE CONFIG
# ==========================================================
st.set_page_config(
    page_title="Defect Vision",
    layout="wide"
)

st.title("Defect Vision")

st.markdown("""
AI-Powered Artwork Comparison and
Defect Detection System for
Apparel Label Inspection
""")


# ==========================================================
# BLUR DETECTION
# ==========================================================
def is_blurry(image, threshold=120):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blur_score = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    return blur_score < threshold


# ==========================================================
# ECC ALIGNMENT (BACKUP)
# ==========================================================
def align_images(reference, image_to_align):

    ref_gray = cv2.cvtColor(
        reference,
        cv2.COLOR_BGR2GRAY
    )

    img_gray = cv2.cvtColor(
        image_to_align,
        cv2.COLOR_BGR2GRAY
    )

    ref_gray = cv2.GaussianBlur(
        ref_gray,
        (5,5),
        0
    )

    img_gray = cv2.GaussianBlur(
        img_gray,
        (5,5),
        0
    )

    scale = 0.5

    ref_small = cv2.resize(
        ref_gray,
        None,
        fx=scale,
        fy=scale
    )

    img_small = cv2.resize(
        img_gray,
        None,
        fx=scale,
        fy=scale
    )

    warp_mode = cv2.MOTION_AFFINE

    warp_matrix = np.eye(
        2,
        3,
        dtype=np.float32
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS |
        cv2.TERM_CRITERIA_COUNT,
        300,
        1e-6
    )

    try:

        _, warp_matrix = cv2.findTransformECC(
            ref_small,
            img_small,
            warp_matrix,
            warp_mode,
            criteria
        )

        aligned = cv2.warpAffine(
            image_to_align,
            warp_matrix,
            (
                reference.shape[1],
                reference.shape[0]
            ),
            flags=(
                cv2.INTER_CUBIC +
                cv2.WARP_INVERSE_MAP
            )
        )

        return aligned

    except cv2.error:

        return cv2.resize(
            image_to_align,
            (
                reference.shape[1],
                reference.shape[0]
            ),
            interpolation=cv2.INTER_AREA
        )


# ==========================================================
# LOAD ML MODEL
# ==========================================================
try:

    ml_model = joblib.load(
        "ml/defect_classifier.pkl"
    )

    ml_available = True

except Exception as e:

    st.warning(
        f"ML model load failed: {e}"
    )

    ml_available = False


# ==========================================================
# SIDEBAR
# ==========================================================
st.sidebar.header("Defect Vision Controls")

Ts = st.sidebar.slider(
    "Saturation Threshold (Ts)",
    0,
    50,
    10
)

Tv = st.sidebar.slider(
    "Value Threshold (Tv)",
    0,
    50,
    15
)

min_area = st.sidebar.slider(
    "Minimum Defect Area (pixels)",
    1,
    200,
    5
)

defect_thresh = st.sidebar.slider(
    "Defect Area Threshold (%)",
    0.0,
    10.0,
    0.5,
    0.1
)


# ==========================================================
# LOGGING
# ==========================================================
LOG_FILE = "inspection_log.csv"


def log_inspection(row):

    file_exists = os.path.isfile(LOG_FILE)

    with open(
        LOG_FILE,
        mode="a",
        newline=""
    ) as f:

        writer = csv.writer(f)

        if not file_exists:

            writer.writerow([
                "Timestamp",
                "Digital File",
                "Printed File",
                "SSIM Score",
                "Defect Area (%)",
                "Defect Regions",
                "Rule-Based Result",
                "ML Result",
                "ML Confidence (%)"
            ])

        writer.writerow(row)


# ==========================================================
# DIGITAL ARTWORK INPUT
# ==========================================================
digital_file = st.file_uploader(
    "Upload Digital Artwork (Image or PDF)",
    type=["png", "jpg", "jpeg", "pdf"]
)

if digital_file:

    file_ext = digital_file.name.split(".")[-1].lower()

    # ======================================================
    # PDF INPUT
    # ======================================================
    if file_ext == "pdf":

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:

            tmp.write(digital_file.read())

            tmp_path = tmp.name

        layout_image = pdf_to_image(tmp_path)

        os.remove(tmp_path)

        extracted_labels = extract_labels_from_layout(
            layout_image
        )

        if len(extracted_labels) == 0:

            st.error(
                "No labels detected in uploaded PDF."
            )

            st.stop()

        st.success(
            f"{len(extracted_labels)} labels detected in PDF."
        )

        selected_index = st.selectbox(
            "Select Label to Compare",
            range(len(extracted_labels))
        )

        img1 = extracted_labels[selected_index]

    else:

        img1 = cv2.imdecode(
            np.frombuffer(
                digital_file.read(),
                np.uint8
            ),
            cv2.IMREAD_COLOR
        )

    # ======================================================
    # PRINTED LABEL INPUT
    # ======================================================
    st.subheader("Printed Label Input")

    input_method = st.radio(
        "Select Printed Label Source",
        [
            "Upload Image",
            "Use Browser Camera"
        ]
    )

    img2 = None

    printed_name = "Camera"

    if input_method == "Upload Image":

        printed_file = st.file_uploader(
            "Upload Printed Artwork",
            type=["png", "jpg", "jpeg"],
            key="printed_upload"
        )

        if printed_file:

            img2 = cv2.imdecode(
                np.frombuffer(
                    printed_file.read(),
                    np.uint8
                ),
                cv2.IMREAD_COLOR
            )

            printed_name = printed_file.name

    else:

        st.info("""
        💡 Tips:
        - Hold camera flat above label
        - Ensure proper lighting
        - Fill most of the frame
        - Avoid blur and shadows
        """)

        camera_image = st.camera_input(
            "Capture Printed Label"
        )

        if camera_image is not None:

            file_bytes = np.asarray(
                bytearray(camera_image.read()),
                dtype=np.uint8
            )

            img2 = cv2.imdecode(
                file_bytes,
                cv2.IMREAD_COLOR
            )

    # ======================================================
    # PROCESSING
    # ======================================================
    if img2 is not None:

        # ==================================================
        # BLUR CHECK
        # ==================================================
        if is_blurry(img2):

            st.error("""
            Captured image is blurry.
            Please capture again.
            """)

            st.stop()

        # ==================================================
        # LABEL DETECTION
        # ==================================================
        corrected = detect_and_correct_label(img2)

        if corrected is None:

            st.warning("""
            Label detection failed.
            Using original image.
            """)

            corrected = img2

        img2 = corrected

        # ==================================================
        # ORB ALIGNMENT
        # ==================================================
        try:

            img2_aligned = orb_homography_align(
                img1,
                img2
            )

            if (
                img2_aligned is None
                or img2_aligned.size == 0
                or img2_aligned.shape != img1.shape
                or np.sum(img2_aligned) == 0
            ):

                raise Exception(
                    "ORB alignment failed"
                )

            img2 = img2_aligned

        except:

            st.warning("""
            ORB alignment failed.
            Using ECC fallback.
            """)

            img2 = align_images(
                img1,
                img2
            )

        # ==================================================
        # INPUT DISPLAY
        # ==================================================
        st.markdown("---")

        st.subheader("Input Comparison")

        input_col1, input_col2 = st.columns(2)

        with input_col1:

            st.markdown("### Digital Artwork")

            st.image(
                cv2.cvtColor(
                    img1,
                    cv2.COLOR_BGR2RGB
                ),
                use_container_width=True
            )

        with input_col2:

            st.markdown("### Printed Artwork")

            st.image(
                cv2.cvtColor(
                    img2,
                    cv2.COLOR_BGR2RGB
                ),
                use_container_width=True
            )

        # ==================================================
        # DEBUG
        # ==================================================
        if st.checkbox(
            "Show Alignment Debug"
        ):

            match_img = visualize_orb_matches(
                img1,
                img2
            )

            if match_img is not None:

                st.subheader(
                    "ORB Feature Matching"
                )

                st.image(
                    cv2.cvtColor(
                        match_img,
                        cv2.COLOR_BGR2RGB
                    ),
                    use_container_width=True
                )


    # ======================================================
    # RUN INSPECTION
    # ======================================================
    if st.button(
        "Run Inspection",
        key="run_inspection_btn"
    ):

        progress_bar = st.progress(0)

        status_text = st.empty()

        # ==================================================
        # STEP 1
        # ==================================================
        status_text.text(
            "🔄 Initializing inspection..."
        )

        progress_bar.progress(10)

        # ==================================================
        # STEP 2
        # ==================================================
        status_text.text(
            "🧠 Comparing artworks..."
        )

        result = compare_images(
            img1,
            img2,
            Ts=Ts,
            Tv=Tv,
            min_area=min_area,
            defect_thresh=defect_thresh
        )

        progress_bar.progress(50)

        rule_result = result["status"]

        # ==================================================
        # STEP 3 - ML
        # ==================================================
        status_text.text(
            "🤖 Running ML classification..."
        )

        if ml_available:

            features = pd.DataFrame([{

                "SSIM Score":
                    result["ssim_score"],

                "Defect Area (%)":
                    result["defect_percentage"],

                "Defect Regions":
                    result["defect_count"]

            }])

            ml_prediction = ml_model.predict(
                features
            )[0]

            probabilities = ml_model.predict_proba(
                features
            )[0]

            confidence = (
                np.max(probabilities) * 100
            )

            ml_result = (
                "DEFECT"
                if ml_prediction == 1
                else "OK"
            )

        else:

            ml_result = "ML NOT AVAILABLE"

            confidence = 0.0

        progress_bar.progress(75)

        # ==================================================
        # STEP 4
        # ==================================================
        status_text.text(
            "📊 Finalizing results..."
        )

        progress_bar.progress(90)

        # ==================================================
        # SUMMARY
        # ==================================================
        st.markdown("---")

        st.subheader("Inspection Summary")

        metric_col1, metric_col2, metric_col3 = st.columns(3)

        with metric_col1:

            st.metric(
                "SSIM Score",
                f"{result['ssim_score']:.4f}"
            )

        with metric_col2:

            st.metric(
                "Defect Area (%)",
                f"{result['defect_percentage']:.2f}"
            )

        with metric_col3:

            st.metric(
                "Defect Regions",
                result["defect_count"]
            )

        # ==================================================
        # RESULT DISPLAY
        # ==================================================
        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if rule_result == "DEFECT":

                st.error(
                    "Rule-Based Result: DEFECT"
                )

            else:

                st.success(
                    "Rule-Based Result: OK"
                )

        with result_col2:

            if ml_available:

                if ml_result == "DEFECT":

                    st.error(
                        f"ML Prediction: DEFECT ({confidence:.2f}%)"
                    )

                else:

                    st.success(
                        f"ML Prediction: OK ({confidence:.2f}%)"
                    )

        # ==================================================
        # OVERLAY BOXES
        # ==================================================
        overlay = img2.copy()

        for (x, y, w, h) in result["boxes"]:

            cv2.rectangle(
                overlay,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                3
            )

        # ==================================================
        # HEATMAP
        # ==================================================
        diff_map = result["diff_map"]

        heatmap = cv2.applyColorMap(
            diff_map,
            cv2.COLORMAP_JET
        )

        heatmap_overlay = cv2.addWeighted(
            img2,
            0.7,
            heatmap,
            0.3,
            0
        )

        # ==================================================
        # VISUAL ANALYSIS
        # ==================================================
        st.markdown("---")

        st.subheader("Visual Inspection Analysis")

        visual_col1, visual_col2 = st.columns(2)

        # ==============================================
        # DIGITAL LABEL
        # ==============================================
        with visual_col1:

            st.markdown(
                "### Digital Reference Artwork"
            )

            st.image(
                cv2.cvtColor(
                    img1,
                    cv2.COLOR_BGR2RGB
                ),
                use_container_width=True
            )

        # ==============================================
        # DEFECT LOCALIZATION
        # ==============================================
        with visual_col2:

            st.markdown(
                "### Defect Localization"
            )

            st.image(
                cv2.cvtColor(
                    overlay,
                    cv2.COLOR_BGR2RGB
                ),
                use_container_width=True
            )

        # ==================================================
        # ANALYSIS TABS
        # ==================================================
        st.markdown("---")

        analysis_tab1, analysis_tab2 = st.tabs([
            "Heatmap Analysis",
            "Binary Defect Mask"
        ])

        # ==============================================
        # HEATMAP TAB
        # ==============================================
        with analysis_tab1:

            st.markdown(
                "### Defect Heatmap"
            )

            st.image(
                cv2.cvtColor(
                    heatmap_overlay,
                    cv2.COLOR_BGR2RGB
                ),
                use_container_width=True
            )

            st.info("""
            Heatmap visualization highlights
            intensity of detected differences.

            🔴 Red / Yellow → High Difference

            🔵 Blue / Green → Low Difference
            """)

        # ==============================================
        # BINARY MASK TAB
        # ==============================================
        with analysis_tab2:

            mask_col1, mask_col2 = st.columns([1,2])

            with mask_col1:

                st.markdown(
                    "### Defect Mask"
                )

                st.image(
                    diff_map,
                    clamp=True,
                    use_container_width=True
                )

            with mask_col2:

                st.markdown(
                    "### Analysis Notes"
                )

                st.info("""
                White regions indicate detected
                differences between the digital
                artwork and printed artwork.
                """)

                if result["defect_percentage"] < 1:

                    st.success(
                        "Severity Level: LOW"
                    )

                elif result["defect_percentage"] < 5:

                    st.warning(
                        "Severity Level: MEDIUM"
                    )

                else:

                    st.error(
                        "Severity Level: HIGH"
                    )

                st.progress(
                    min(
                        result["defect_percentage"] / 10,
                        1.0
                    )
                )

        # ==================================================
        # FEATURE DEBUG
        # ==================================================
        with st.expander(
            "Advanced ML Feature Details"
        ):

            st.write({

                "SSIM Score":
                    result["ssim_score"],

                "Defect Area (%)":
                    result["defect_percentage"],

                "Defect Regions":
                    result["defect_count"],

                "Rule-Based Result":
                    rule_result,

                "ML Result":
                    ml_result,

                "ML Confidence":
                    f"{confidence:.2f}%"
            })

        # ==================================================
        # LOGGING
        # ==================================================
        status_text.text(
            "💾 Saving inspection log..."
        )
        log_inspection([

            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            digital_file.name,

            printed_name,

            f"{result['ssim_score']:.4f}",

            f"{result['defect_percentage']:.2f}",

            result["defect_count"],

            rule_result,

            ml_result,

            f"{confidence:.2f}"

        ])

        progress_bar.progress(100)

        status_text.text(
            "✅ Inspection completed!"
        )

        st.success(
            "Inspection completed and logged successfully."
        )


# ==========================================================
# DASHBOARD
# ==========================================================
st.markdown("---")

if st.checkbox(
    "Show ML vs Rule Comparison Dashboard"
):

    st.header(
        "Defect Vision Analytics Dashboard"
    )

    st.subheader("Manage Inspection Logs")

    control_col1, control_col2 = st.columns(2)

    # ======================================================
    # EXPORT
    # ======================================================
    with control_col1:

        st.write("")

        if os.path.exists(LOG_FILE):

            try:

                df_export = pd.read_csv(
                    LOG_FILE
                )

                csv_data = df_export.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="📥 Export Log (CSV)",
                    data=csv_data,
                    file_name=(
                        f"inspection_log_"
                        f"{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
                    ),
                    mime="text/csv",
                    use_container_width=True
                )

            except:

                st.button(
                    "📥 Export Log",
                    disabled=True,
                    use_container_width=True
                )

    # ======================================================
    # CLEAR LOG
    # ======================================================
    with control_col2:

        st.write("")

        if st.button(
            "🗑️ Clear Log",
            use_container_width=True
        ):

            if os.path.exists(LOG_FILE):

                os.remove(LOG_FILE)

                st.success(
                    "Inspection log cleared."
                )

                st.rerun()

            else:

                st.info(
                    "No log file found."
                )

    st.markdown("---")

    # ======================================================
    # ANALYTICS
    # ======================================================
    if os.path.exists(LOG_FILE):

        try:

            df = pd.read_csv(LOG_FILE)

            if df.empty:

                st.warning(
                    "Log file is empty."
                )

                st.stop()

        except Exception as e:

            st.error(
                f"Error loading log file: {e}"
            )

            st.stop()

        total = len(df)

        agreement = (
            df["Rule-Based Result"]
            ==
            df["ML Result"]
        ).sum()

        disagreement = total - agreement

        agreement_rate = (
            (agreement / total) * 100
            if total > 0
            else 0
        )

        analytics_col1, analytics_col2, analytics_col3 = st.columns(3)

        analytics_col1.metric(
            "Total Inspections",
            total
        )

        analytics_col2.metric(
            "Agreement Count",
            agreement
        )

        analytics_col3.metric(
            "Agreement Rate (%)",
            f"{agreement_rate:.2f}"
        )

        st.write(
            f"Disagreement Count: {disagreement}"
        )

        comparison_data = pd.DataFrame({

            "Category": [
                "Agreement",
                "Disagreement"
            ],

            "Count": [
                agreement,
                disagreement
            ]

        })

        st.bar_chart(
            comparison_data.set_index(
                "Category"
            )
        )

        if disagreement > 0:

            st.subheader(
                "Disagreement Cases"
            )

            st.dataframe(

                df[
                    df["Rule-Based Result"]
                    !=
                    df["ML Result"]
                ],

                use_container_width=True
            )

        if st.checkbox(
            "Show Full Log Data"
        ):

            st.dataframe(
                df,
                use_container_width=True
            )

    else:

        st.info(
            "No inspection log found yet."
        )
st.markdown("---")

st.caption(
    "Defect Vision | AI-Based Apparel Label Defect Detection System"
)