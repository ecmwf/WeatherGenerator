```
# Make sure you have a recent version of gcc in your environment
# Make sure your python includes cpython (if you do not use uv's python)

# install uv 
# Suggested solution for HPC systems:
%>curl -LsSf https://astral.sh/uv/install.sh | sh
 
# git clone / fork WeatherGenerator repo
%>cd WeatherGenerator
%>./scripts/actions.sh sync
 
 
%>uv run train
```

## Four-way spatial attention on JUPITER

Use one Booster node and the JUPITER Slurm launcher that runs
`scripts/install_transformer_engine_jupiter.sh` after the GPU environment sync.
Enable the HEALPix K/V ring with these launcher overrides:

```bash
--nodes=1 --options distributed.spatial_parallel.size=4 \
    distributed.spatial_parallel.kv_ring_attention=true \
    distributed.data_parallel.with_fsdp=false
```

This mode requires dense global assimilation and forecast attention, physical
prediction losses, and no register or class tokens or query aggregation blocks.
It uses the same contiguous HEALPix ID range for each rank in the encoder,
forecast engine, and decoder.
