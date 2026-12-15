```
# Make sure you have a recent version of gcc in your environment
# Make sure your python includes cpython (if you do not use uv's python)

# install uv 
# The project needs uv 0.13.15 or newer (required-version in pyproject.toml).
# Suggested solution for HPC systems:
%>curl -LsSf https://astral.sh/uv/install.sh | sh
# If your uv is older, update it (Homebrew: brew upgrade uv):
%>uv self update
 
# git clone / fork WeatherGenerator repo
%>cd WeatherGenerator
%>./scripts/actions.sh sync
 
 
%>uv run train
```
