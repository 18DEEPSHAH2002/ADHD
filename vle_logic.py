import json
import os

def load_data(filepath="vle_data.json"):
    """Loads VLE data from a JSON file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file {filepath} not found.")

    with open(filepath, 'r') as f:
        data = json.load(f)
    return data

def build_lookup(data):
    """
    Builds a lookup dictionary from CSC ID to (SMO Name, VLE Name, Form URL).
    Assumes CSC IDs are unique.
    """
    lookup = {}
    for smo_name, details in data.items():
        vles = details.get("vles", [])
        for vle in vles:
            csc_id = vle.get("csc_id")
            vle_name = vle.get("name")
            form_url = vle.get("form_url")
            if csc_id:
                # Store tuple (SMO Name, VLE Name, Form URL)
                lookup[csc_id] = (smo_name, vle_name, form_url)
    return lookup

def get_details_by_csc(csc_id, lookup):
    """Returns (smo_name, vle_name, form_url) if found, else None."""
    return lookup.get(csc_id)
