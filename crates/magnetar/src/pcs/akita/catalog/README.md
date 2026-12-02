Derived from Akita's binary-source example (https://github.com/LayerZero-Labs/akita,
crates/akita-pcs/examples/binary_full_size/{catalog,claims,config,native_catalog}.rs, formerly
binary_source_full_size/; `plan.rs` is `catalog.rs` with `claims.rs`'s source descriptor, the rest of `claims.rs` and the
unused benchmark entry points dropped): copied from an unpublished development revision, then adapted to the `binary` module
names and the word-claim API of the commit the crate depends on (90af197f0671d5ddbfaa531597d8a8b66048734e, branch
`experimental`). They load the pinned native catalog rows; keep their planning identical. That commit's example is
generic over the root field and adds the selectable dense lane layout; these copies keep the P128 configuration and
the lane layout off.

Copyright (c) 2025 a16z. Licensed under the MIT License or the Apache License, Version 2.0, at your option; the
licence texts are in LICENSE-MIT and LICENSE-APACHE at the root of this repository. See NOTICE.
