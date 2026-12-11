# OMR fixes still needed

Generated from team_pieces/merged/ (measure numbers are counted across pages after merging).
Fix in MuseScore against the page images, save the corrected PAGE as team_pieces/fixed/<piece>/<same file name>.mxl, then rerun `python team_pieces/merge_pages.py`.

## Needs Audiveris re-export (the .omr projects are correct)

- **piece2** (Tell Me Josey Whar You Bin?): page 2 has an .omr project but no exported .mxl: re-export from Audiveris
- **piece6** (Ozhidanie (Expectation Waltz)): the exported .mxl was a copy of piece8 page 2 (removed); re-export `piece6_pg1.omr` from Audiveris
- **piece9** (From These Dear Mountains (Von meinem Bergli)): the exported .mxl was a copy of piece10 page 2 (removed); re-export `piece9_pg1.omr` from Audiveris

## Measures whose length does not match the time signature

### piece1: Il Hilwa Di (3 measures)

m48, m57, m61

### piece3: Down by the Riverside (27 measures)

m5, m7, m9, m10, m11, m12, m13, m14, m15, m16, m17, m26, m27, m29, m31, m32, m34, m36, m38, m39, m40, m42, m44, m46, m47, m48, m49

### piece4: Lokakuun Polkka (October's Polka) (6 measures)

m12, m13, m20, m21, m25, m26

### piece5: Izleglo mi gluvche (17 measures)

m3, m4, m5, m7, m8, m9, m10, m11, m12, m14, m17, m18, m20, m24, m27, m32, m33

### piece7: Banjo Breakdown (3 measures)

m4, m16, m17

### piece8: On the Alma (Auf der Alma) (6 measures)

m6, m7, m9, m16, m18, m25

### piece10: Feng Yang Hua Gu (2 measures)

m3, m13

### beethoven: Piano Sonata No. 14 "Moonlight", I (66 measures)

m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15, m16, m17, m18, m19, m20, m21, m22, m23, m24, m25, m26, m27, m28, m29, m30, m31, m32, m33, m34, m35, m36, m37, m38, m39, m40, m41, m42, m43, m44, m45, m46, m47, m48, m49, m50, m51, m52, m53, m54, m55, m56, m57, m58, m59, m60, m61, m62, m63, m64, m65, m66, m67

