# Private packaging and restoration

The packaging tool creates a private code archive and a separate, uncompressed, split tar stream of the assets. GNU tar preserves the hard links in the deduplicated asset tree; all parts are needed for extraction. Original server files are not modified. Allow approximately the size of the assets plus temporary free-space headroom. Keep the output directory private until redistribution rights and author approval are confirmed.

## Restore (Linux with GNU tar)

Download all parts and `SHA256SUMS.txt` into one directory, then run:

```bash
sha256sum -c SHA256SUMS.txt
mkdir -p restored
# The part names have fixed-width numeric suffixes.
cat assets.tar.part-* | tar -xf - -C restored
tar -xzf code.tar.gz -C restored
cd restored/PAA_reproduction_draft
python3 tools/replay_table4.py
python3 tools/run_table4_portable.py --assets ../PAA_release_assets_private
```

The archive is a packaging candidate, not a guarantee of a clean-room reproduction. Do not publish the archive automatically. Review rights, source confidentiality, the evaluation limitations and the actual availability statement before publication. For any public release, retain the evaluation protocol and audit documentation.
