"""Streamlit page shells for the project reporting handoffs."""

import os

import streamlit as st


def performance():
    """Display the model performance page."""
    st.title("Model performance")


def experiments():
    """Display the experiments page."""
    st.title("Experiments")


def design():
    """Display the design decisions page."""
    st.title("Design decisions")


def data():
    """Display the data page."""
    st.title("Data")


def about():
    """Display the about and how to rerun page."""
    st.title("About and how to rerun")


def setting(key, default=""):
    """Read operator settings from the environment or top-level Streamlit secrets."""
    if key in os.environ:
        return os.environ[key]
    try:
        return str(st.secrets.get(key, default))
    except FileNotFoundError:
        return default
