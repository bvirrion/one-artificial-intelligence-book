# 3. Matrices as Transformations --- brief and source ledger

## Brief

- **Kind.** lesson (16 pp)
- **Hook.** Four numbers rotate a picture. Given a before and an after, you can read those four numbers straight off the page.
- **Sections.** A picture as points; A matrix times a vector; Reading a matrix from its columns; Rotation, scaling, shear; Area and the determinant; What is not linear; Undoing a map; From points to pixels.
- **Defines.** matrix; matrix-vector product; linear map; rotation matrix; shear; determinant; singular matrix; inverse matrix; transpose.
- **Listing arc.** s01 the letter F as an array of points of shape (n, 2); s02 scale it with two lines of arithmetic, per point; s03 the same as a matrix-vector product: by loop as rows dot vector, then with @; s04 the columns are where e1 and e2 land: read a matrix from a picture; s05 rotation by theta: build R, rotate F; s06 np.cos(30) is not 30 degrees: F rotates by the wrong angle with no error; s07 points in rows: pts @ R rotates the other way (it applies the transpose). Check against R @ pts.T; s08 shear and scale; the area of F by the shoelace formula against det(M); a reflection has a negative determinant; s09 read a mystery matrix from a before and after, as the outline promises; a noisy version waits for ch. 5; s10 test linearity as a property: f(a + b) = f(a) + f(b) and f(0) = 0; a translation fails it; s11 a singular map flattens F to a line: det 0; np.linalg.inv raises LinAlgError; s12 the inverse undoes it; a rotation's inverse is its transpose, checked to about 1e-16; s13 pixels: a 64 by 64 crop, rotate by mapping each source pixel forward and rounding: holes in the result; s14 the fix: for each output pixel, ask where it came from, with the inverse matrix; Laptop: instant. The raster steps loop over 4 096 pixels
- **Staged failures.** wrong: degrees passed where radians are expected; wrong: points in rows give the opposite rotation; crashes: inverting a singular matrix; wrong: forward pixel mapping leaves holes
- **Figures.** chart: F and a grid before and after, four panels (points from a script's CSV); chart: the mystery map, before and after with the columns marked; image as a matrix plot from CSV: forward mapping with holes against inverse mapping
- **Data.** A 64 by 64 grey crop of china.jpg from scikit-learn's bundled images (load_sample_image), CC BY 2.0, attribution in the caption; flower.jpg is not used, because its bundled README's attribution is inconsistent. Written as a small CSV for matrix plots.
- **Weekend problem.** Reading a map from two points. Named result: the two-point recipe, and its error amplification, about 1/sin(angle) between the two points, measured as the points approach a line.
- **Facts to verify.** Photo licence and credit: scikit-learn images README and the Flickr page (CC BY 2.0). Nothing else external

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | The sample image `china.jpg` is IMG_2143 by Daniel Büchele, CC BY 2.0 | Flickr page | https://www.flickr.com/photos/danielbuechele/6061409035/ | 2026-11-05 | Page states author and licence ("Some rights reserved") | Figure of the pixels |
| F2 | The bundled README gives the licence CC BY 2.0 and the attribution danielbuechele | scikit-learn `datasets/images/README.txt` | https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/images/README.txt | 2026-11-05 | Local copy of version 1.7.2 read | Figure of the pixels |

## What the experiments changed

- The brief planned "inv raises LinAlgError" as the whole story. A first try with a decimal matrix ([[0.1, 0.2], [0.3, 0.6]]) was singular exactly in floats and still raised. [[0.1, 0.7], [0.3, 2.1]] is singular on paper, has det about 3e-17 in floats, inverts with entries of 6e16 and no error, and `Minv @ M` is far from the identity. Added as a second failure.
- Exercise 8: the planned comparison (round trip, nearest against bilinear) came out with bilinear worse, 13.3 against 5.2. Nearest returns 84.9% of pixels exactly, because it is a rearrangement; bilinear blurs. Against a known smooth pattern, bilinear is ten times better. The exercise now measures both and asks why they disagree.
- Weekend problem: the amplification is not merely "about 1/sin": the root mean square error in M is exactly 2 sigma / sin(phi) for unit vectors, by a short proof, and measured ratios are 0.99 to 1.00.
- Best pair of F's corners beats a right angle (0.47 against 1.41), since long baselines also help. The problem says so.
