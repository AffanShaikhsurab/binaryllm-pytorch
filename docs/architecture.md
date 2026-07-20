# Architecture

The package is layered to keep scientific choices observable:

1. `binary_llm.math` implements input-channel scaling, analytical and learned
   row scales, sign views, and the stable progressive operator.
2. `binary_llm.adapters` inventories physical tensors before replacement.
   Attention and FFN matrix weights are the binary body; every other tensor is
   explicitly excluded.
3. `binary_llm.export` supplies grouped symmetric Q4 storage for declared
   exclusions. Binary payload packing and a production runtime are not claimed
   in this initial public release.
4. `binary_llm.orchestration.acquisition` acquires a full-revision-pinned
   Hugging Face snapshot only after network opt-in, then writes an exact
   path/size/SHA-256 manifest.
5. `binary_llm.cli` validates environments/configs and requires exact-config
   environment smoke evidence plus explicit cost acknowledgement before a
   full-run authorization manifest.

The effective binary linear has four views: dense reference, Stage-1 training,
progressive, and final sign. Scales remain floating point and must be included
in storage and memory accounting.
