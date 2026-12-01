import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# EduPro dashboard: keep app.py in the main EduPro project folder.
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

st.set_page_config(page_title="EduPro | Student Insights", page_icon="🎓", layout="wide")

@st.cache_data
def load_csv(candidates):
    for path in candidates:
        if path.exists():
            try:
                return pd.read_csv(path, dtype={"UserID": str, "CourseID": str})
            except Exception as e:
                st.warning(f"Could not read {path.name}: {e}")
    return pd.DataFrame()

segments = load_csv([DATA / "student_segments.csv"])
recommendations = load_csv([
    DATA / "all_recommendations.csv",
    DATA / "personalized_course_recommendations.csv",
    OUTPUTS / "personalized_course_recommendations.csv",
])
users = load_csv([DATA / "users_clean.csv"])
courses = load_csv([DATA / "courses_clean.csv"])
transactions = load_csv([DATA / "transactions_clean.csv"])

st.title("🎓 EduPro")
st.subheader("Student Segmentation & Personalized Course Recommendation System")
st.caption("Explore learner groups and discover course recommendations generated from enrollment patterns.")

if segments.empty:
    st.error("student_segments.csv not found. Run Notebook 04 and save the student segments first.")
    st.info("Expected location: EduPro/data/processed/student_segments.csv")
    st.stop()

# Keep identifiers as strings; U00001 is not a numeric ID.
if "UserID" in segments.columns:
    segments["UserID"] = segments["UserID"].astype(str)

cluster_col = next((c for c in ["Cluster", "cluster", "Segment", "segment"] if c in segments.columns), None)
if cluster_col is None:
    st.error("The student segments file has no Cluster column. Re-run Notebook 04 and save student_segments.csv.")
    st.write("Columns found:", list(segments.columns))
    st.stop()

# Sidebar filters
st.sidebar.header("Dashboard filters")
clusters = sorted(segments[cluster_col].dropna().unique(), key=lambda x: str(x))
selected_clusters = st.sidebar.multiselect("Select student segment(s)", clusters, default=clusters)
filtered = segments[segments[cluster_col].isin(selected_clusters)]

# KPI cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Students", f"{segments['UserID'].nunique():,}" if "UserID" in segments else f"{len(segments):,}")
c2.metric("Segments Identified", f"{segments[cluster_col].nunique():,}")
c3.metric("Students in View", f"{len(filtered):,}")
c4.metric("Recommendations", f"{len(recommendations):,}" if not recommendations.empty else "Not loaded")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Student segment distribution")
    counts = filtered[cluster_col].value_counts().sort_index()
    st.bar_chart(counts)
with right:
    st.subheader("Segment profile")
    numeric_cols = filtered.select_dtypes(include="number").columns.tolist()
    # Exclude cluster label from average feature summaries
    numeric_features = [c for c in numeric_cols if c != cluster_col]
    if numeric_features:
        profile = filtered.groupby(cluster_col)[numeric_features].mean().round(2)
        st.dataframe(profile, use_container_width=True)
    else:
        st.write("No numeric learner features available for comparison.")

st.subheader("Explore a student")
if "UserID" in segments.columns:
    ids = sorted(segments["UserID"].dropna().astype(str).unique())
    chosen_id = st.selectbox("Student ID", ids)
    student = segments[segments["UserID"].astype(str) == chosen_id]
    st.write("**Student segment:**", student.iloc[0][cluster_col])
    # Display safe feature data only (do not expose names/emails)
    safe_cols = [c for c in student.columns if c.lower() not in ["username", "email", "name"]]
    st.dataframe(student[safe_cols], use_container_width=True, hide_index=True)

    st.subheader("Personalized course recommendations")
    if recommendations.empty:
        st.warning("Recommendation CSV was not found. Run Notebook 05 and save its final recommendations.")
        st.caption("Expected: data/processed/all_recommendations.csv or personalized_course_recommendations.csv")
    else:
        if "UserID" in recommendations.columns:
            recommendations["UserID"] = recommendations["UserID"].astype(str)
            student_recs = recommendations[recommendations["UserID"] == chosen_id]
            if student_recs.empty:
                st.info("No recommendations found for this student ID in the current file.")
            else:
                # Hide raw identifier column in recommendation list
                display_cols = [c for c in student_recs.columns if c.lower() not in ["userid", "username", "email"]]
                st.dataframe(student_recs[display_cols], use_container_width=True, hide_index=True)
        else:
            st.warning("Recommendations file does not contain a UserID column.")
            st.dataframe(recommendations.head(20), use_container_width=True)

st.divider()
st.subheader("Course insights")
if not courses.empty:
    category_col = next((c for c in ["CourseCategory", "Category", "course_category"] if c in courses.columns), None)
    name_col = next((c for c in ["CourseName", "Course", "course_name"] if c in courses.columns), None)
    if category_col:
        st.write("Courses by category")
        st.bar_chart(courses[category_col].value_counts())
    if name_col:
        st.write("Course catalogue")
        st.dataframe(courses, use_container_width=True, hide_index=True)
elif not transactions.empty:
    st.caption("Course catalogue file not found; transaction data is available.")
else:
    st.caption("Add courses_clean.csv to data/processed to show catalogue insights.")

st.caption("Project note: the dataset contains transactions/enrollments, not course-completion outcomes. This dashboard describes enrollment-based segments and recommendations.")
