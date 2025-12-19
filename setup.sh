#!/bin/bash

# ======================================
# Streamlit config for deployment
# ======================================

# Create config folder if it doesn't exist
mkdir -p ~/.streamlit/

# Write the config.toml file
echo "\
[server]\n\
port = \$PORT\n\
enableCORS = false\n\
headless = true\n\
" > ~/.streamlit/config.toml

echo "Streamlit configuration created at ~/.streamlit/config.toml"
