# Method overview

OpenProspect combines evidence layers into a ranked map for mineral exploration screening. The layers it handles include terrain and drainage derived from public elevation data, geochemical and structural layers, and known occurrences used for checking results.

Each layer carries an evidence label that states its quality: verified, reported, assumed or unknown. Every run writes a manifest that records its configuration and the checksum of each layer, so a third party can repeat it and compare.

All demonstrations that include geochemistry or occurrences use synthetic data, and nothing here is a statement about real mineralisation.

See the README for how to run it.
