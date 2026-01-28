import streamlit as st
import streamlit.components.v1 as components
from vle_logic import load_data, build_lookup, get_details_by_csc

st.set_page_config(page_title="VLE Form Portal", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .stApp {
        background: #f0f2f6;
    }
    section[data-testid="stSidebar"] > div {
        background-color: #ffffff;
    }
    .main-container {
        padding: 2rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        background: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def get_data():
    try:
        data = load_data()
        lookup = build_lookup(data)
        return data, lookup
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return {}, {}

data, lookup = get_data()

st.title("VLE Form Portal")
st.markdown("Please enter your details below to access the form.")

col1, col2, col3 = st.columns(3)

csc_id = col1.text_input("CSC ID (Write this first)", "").strip()

# Determine defaults based on CSC ID
default_smo_index = 0
found_smo = None
found_vle = None
found_form_url = None

smo_options = list(data.keys())
smo_options.sort()

if not smo_options:
    st.error("No SMO data available.")
    st.stop()

if csc_id in lookup:
    found_smo, found_vle, found_form_url = lookup[csc_id]
    if found_smo in smo_options:
        default_smo_index = smo_options.index(found_smo)

# SMO Selection
selected_smo = col3.selectbox("SMO Name", smo_options, index=default_smo_index)

# VLE Selection
vle_options = []
vle_index = 0

if selected_smo:
    vle_list = data[selected_smo]["vles"]
    # Sort by name, but we need to keep track of objects if we want form_url from manual selection?
    # But currently validation requires CSC ID match, which gives us the form_url from lookup.
    # So we just need names for dropdown.
    vle_names = sorted(list(set([v["name"] for v in vle_list]))) # Use set to avoid dupes if any
    vle_options = vle_names

    # Try to auto-select if matches CSC ID
    if found_smo == selected_smo and found_vle in vle_options:
        vle_index = vle_options.index(found_vle)

selected_vle = col2.selectbox("VLE Name", vle_options, index=vle_index)

# Logic to show form
show_form = False
final_form_url = ""

if csc_id and selected_smo and selected_vle:
    # Validation
    if csc_id in lookup:
        match_smo, match_vle, match_form_url = lookup[csc_id]
        if match_smo == selected_smo and match_vle == selected_vle:
            show_form = True
            final_form_url = match_form_url
        else:
            st.warning("Details do not match the CSC ID provided.")
    else:
        st.error("CSC ID not found in the database.")

st.markdown("---")

if show_form:
    st.subheader(f"Form for {selected_smo}")

    # Attempt to embed
    if final_form_url:
        components.iframe(final_form_url, height=800, scrolling=True)
        st.markdown(f"[Open in new tab]({final_form_url})")
    else:
        st.error("Form URL not found.")

elif not csc_id:
    st.info("Please enter your CSC ID.")
