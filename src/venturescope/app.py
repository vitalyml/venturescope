"""Minimal Streamlit entrypoint."""

import streamlit as st


def main() -> None:
    st.set_page_config(page_title="VentureScope")
    st.title("VentureScope")
    st.write("Minimal project template.")


if __name__ == "__main__":
    main()
