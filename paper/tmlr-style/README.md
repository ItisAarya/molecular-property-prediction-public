# TMLR style files

Vendored verbatim from <https://github.com/JmlrOrg/tmlr-style-file> so that
`python -m scripts.make_latex --tmlr` is reproducible without network access.
`LICENSE` is theirs. Do not edit these files; re-copy them from upstream instead.

`tmlr.sty` supplies the anonymous title block itself: loaded with no option it prints
"Anonymous authors / Paper under double-blind review", with `[preprint]` it prints the
author block, and with `[accepted]` it adds the OpenReview link. The build picks the
option, so anonymity is not something the author has to remember to switch on.
