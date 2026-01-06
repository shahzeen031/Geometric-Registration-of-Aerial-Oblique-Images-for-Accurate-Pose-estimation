# Detailed Step-by-Step Algorithm: KNN-Based Footprint Overlap Detection with SDC Termination

## Overview

This algorithm detects overlapping image footprints using K-nearest neighbors (KNN) search with sequential intersection tests and Spatial Data Continuity (SDC) termination conditions.

---

## Step 0: Preprocessing - Extract Image Footprints

### Input
- Directory containing GeoTIFF files
- Each GeoTIFF represents one image footprint

### Process
1. For each GeoTIFF file:
   - Read the GeoTIFF file
   - Extract the 4 corner coordinates (image corners projected to average elevation plane)
   - The 4 corners form a polygon representing the footprint
   - Compute the centroid (central location) of the footprint polygon
   - Store: footprint polygon `g_k`, centroid `c_k = (x_k, y_k)`, filename

### Output
- Set of footprints: `G = {g_1, g_2, ..., g_M}` where M is the total number of footprints
- Set of centroids: `C = {c_1, c_2, ..., c_M}` where `c_k = (x_k, y_k)` for footprint `g_k`

---

## Step 1: Build Spatial Index Tree (KNN Structure)

### Input
- Set of centroids: `C = {c_1, c_2, ..., c_M}`

### Process
1. Convert centroids to array format: `centroids_array = [(x_1, y_1), (x_2, y_2), ..., (x_M, y_M)]`
2. Build KNN spatial index:
   - Use K-d tree or ball tree algorithm
   - Index all centroid locations
   - This enables fast K-nearest neighbor queries

### Output
- KNN index structure that can query nearest neighbors for any given centroid

### Parameters
- **K**: Maximum number of nearest neighbors to retrieve per target (parameter)

---

## Step 2: Initialize Output Set

### Process
1. Create an empty set `P` to store overlapping pairs
   - `P = {}` (empty set)

### Output
- `P`: Will contain pairs `(t, n)` where footprints `g_t` and `g_n` intersect

---

## Step 3: For Each Target Footprint - Sequential Intersection Tests

For each target footprint index `t` from 1 to M:

### 3.1: Initialize Indicators for Target t

#### Four-Quadrant Indicator (Q)
- **Structure**: Array of 5 elements `Q = [Q_1, Q_2, Q_3, Q_4, Q_5]`
- **Initialization**:
  - `Q_1 = 0` (quadrant 1 flag)
  - `Q_2 = 0` (quadrant 2 flag)
  - `Q_3 = 0` (quadrant 3 flag)
  - `Q_4 = 0` (quadrant 4 flag)
  - `Q_5 = 4` (counter: number of zeros in Q_1 to Q_4, initially all are 0, so count = 4)

#### Non-Intersection Indicator (N)
- **Structure**: Two values `N = (N_flag, N_count)`
- **Initialization**:
  - `N_flag = FALSE` (flag indicating continuous non-intersections)
  - `N_count = 0` (counter for continuous non-intersection tests)

---

### 3.2: Query K Nearest Neighbors

### Process
1. Query the KNN index with target centroid `c_t = (x_t, y_t)`
2. Retrieve K+1 nearest neighbors (including target itself)
3. Sort neighbors by distance in ascending order (closest first)
4. Remove target itself from the neighbor list (exclude self)
5. Result: ordered list of neighbor indices `neighbors = [n_1, n_2, ..., n_K]` sorted by increasing distance

### Output
- `neighbors`: List of neighbor indices, sorted by distance from target

---

### 3.3: Sequential Intersection Tests Loop

For each neighbor `n` in `neighbors` (processed in ascending distance order):

#### Substep 3.3.1: Determine Quadrant Index

**Input**:
- Target centroid: `c_t = (x_t, y_t)`
- Neighbor centroid: `c_n = (x_n, y_n)`

**Process**:
Calculate quadrant index `i` of neighbor `n` relative to target `t`:

```
Quadrant mapping (4-quadrant system):
- Quadrant 1 (NE): x_n >= x_t AND y_n >= y_t  → i = 1
- Quadrant 2 (NW): x_n < x_t AND y_n >= y_t   → i = 2
- Quadrant 3 (SW): x_n < x_t AND y_n < y_t    → i = 3
- Quadrant 4 (SE): x_n >= x_t AND y_n < y_t   → i = 4
```

**Output**:
- `i`: Quadrant index in {1, 2, 3, 4}

---

#### Substep 3.3.2: Perform Polygon Intersection Test

**Input**:
- Target footprint polygon: `g_t`
- Neighbor footprint polygon: `g_n`

**Process**:
Test if polygons intersect:
- `intersects = polygon_intersects(g_t, g_n)`
- Returns `TRUE` if `g_t ∩ g_n ≠ ∅` (polygons overlap)
- Returns `FALSE` if `g_t ∩ g_n = ∅` (polygons do not overlap)

**Output**:
- `intersects`: Boolean value (TRUE or FALSE)

---

#### Substep 3.3.3: Update Indicators According to Intersection Result

##### Case A: Intersection Occurs (intersects == TRUE)

**Update Four-Quadrant Indicator (Q) - Equation (2):**

```
If intersects == TRUE:
    If Q_i == 0:  // Quadrant i was not yet marked
        Q_i = 1              // Mark quadrant i as having intersection
        Q_5 = Q_5 - 1        // Decrease counter (one less zero)
    Else:  // Q_i == 1
        // Do nothing (quadrant already marked)
```

**Update Non-Intersection Indicator (N) - Equation (3):**

```
If intersects == TRUE:
    N_flag = FALSE           // Reset flag (no longer in non-intersection streak)
    N_count = 0              // Reset counter (interrupted non-intersection streak)
```

**Store Overlap Pair:**
- Add pair `(t, n)` to output set `P`
- Optionally store as `(min(t, n), max(t, n))` to ensure canonical ordering

---

##### Case B: No Intersection (intersects == FALSE)

**Update Four-Quadrant Indicator (Q):**
```
If intersects == FALSE:
    // Q_1, Q_2, Q_3, Q_4 remain unchanged (no updates to quadrant flags)
    // Q_5 remains unchanged (counter stays the same)
```

**Update Non-Intersection Indicator (N):**

```
If intersects == FALSE:
    N_flag = TRUE            // Set flag (in non-intersection streak)
    N_count = N_count + 1    // Increment counter (accumulate continuous non-intersections)
```

---

#### Substep 3.3.4: Check Termination Conditions (SDC Termination)

After updating indicators, check if termination conditions are met:

**Termination Condition 1: Four-Quadrant Stop**
```
IF Q_5 == 4:
    BREAK (stop processing remaining neighbors for this target)
```

**Interpretation**: 
- `Q_5 == 4` means all four quadrants (Q_1, Q_2, Q_3, Q_4) are still 0
- This indicates no intersections have been found in any quadrant so far
- Based on SDC (Spatial Data Continuity), continuing to check farther neighbors is unlikely to find overlaps
- This avoids exhausted intersection tests while maintaining sufficient coverage

**Termination Condition 2: Non-Intersection Streak Stop**
```
IF N_count > TI:
    BREAK (stop processing remaining neighbors for this target)
```

**Interpretation**:
- `N_count > TI` means we've encountered more than `TI` continuous non-intersections
- Based on SDC, if we've checked many consecutive neighbors without finding overlaps, further neighbors are unlikely to overlap
- `TI` is a specified threshold parameter

**Action**:
- If either condition is TRUE, break out of the neighbor loop for target `t`
- Continue to next target footprint

---

## Step 4: Output Results

### Process
1. After processing all targets, the set `P` contains all overlapping pairs
2. Optionally output `P` to CSV file with columns:
   - Target_Index
   - Target_Filename
   - Neighbor_Index
   - Neighbor_Filename

### Output
- `P`: Set of overlapping pairs `(t, n)` where `g_t ∩ g_n ≠ ∅`

---

## Summary of Key Equations

### Equation (2): Four-Quadrant Indicator Update

```
For intersection test between target g_t and neighbor g_n in quadrant i:

IF (g_t ∩ g_n ≠ ∅) THEN:
    IF Q_i == 0 THEN:
        Q_i = 1
        Q_5 = Q_5 - 1
    END IF
END IF
```

### Equation (3): Non-Intersection Indicator Update

```
IF (g_t ∩ g_n ≠ ∅) THEN:
    N_flag = FALSE
    N_count = 0
ELSE:
    N_flag = TRUE
    N_count = N_count + 1
END IF
```

---

## Algorithm Parameters

1. **K**: Number of nearest neighbors to check per target footprint
   - Larger K: More thorough search, slower execution
   - Smaller K: Faster execution, may miss some overlaps

2. **TI**: Threshold for continuous non-intersections
   - Larger TI: More neighbors checked, slower but more complete
   - Smaller TI: Faster termination, may miss overlaps in sparse areas

---

## Algorithm Pseudocode

```
INPUT: GeoTIFF directory, K, TI
OUTPUT: Set P of overlapping pairs

// Step 0: Extract footprints
G = {}  // Set of footprint polygons
C = {}  // Set of centroids
FOR each GeoTIFF file:
    g_k = extract_footprint_polygon(file)
    c_k = compute_centroid(g_k)
    G.add(g_k)
    C.add(c_k)
END FOR
M = |G|

// Step 1: Build KNN index
KNN_index = build_KNN_index(C)

// Step 2: Initialize output
P = {}  // Empty set

// Step 3: For each target
FOR t = 1 to M:
    // 3.1: Initialize indicators
    Q = [0, 0, 0, 0, 4]  // [Q1, Q2, Q3, Q4, Q5]
    N_flag = FALSE
    N_count = 0
    
    // 3.2: Query K nearest neighbors
    neighbors = KNN_query(KNN_index, c_t, K)  // Sorted by distance, exclude self
    
    // 3.3: Sequential intersection tests
    FOR each n in neighbors:
        // 3.3.1: Determine quadrant
        i = quadrant_index(c_t, c_n)
        
        // 3.3.2: Intersection test
        intersects = polygon_intersects(g_t, g_n)
        
        // 3.3.3: Update indicators
        IF intersects:
            IF Q[i] == 0:
                Q[i] = 1
                Q[5] = Q[5] - 1
            END IF
            N_flag = FALSE
            N_count = 0
            P.add((t, n))
        ELSE:
            N_flag = TRUE
            N_count = N_count + 1
        END IF
        
        // 3.3.4: Check termination
        IF Q[5] == 4:
            BREAK
        END IF
        IF N_count > TI:
            BREAK
        END IF
    END FOR
END FOR

// Step 4: Output results
RETURN P
```

---

## Implementation Notes

1. **Polygon Representation**: Use Shapely Polygon objects for intersection tests
2. **KNN Index**: Use scikit-learn NearestNeighbors with 'kd_tree' or 'ball_tree' algorithm
3. **Coordinate Systems**: Ensure centroids and polygons use consistent coordinate system
4. **Performance**: The SDC termination conditions significantly reduce computation by avoiding exhaustive tests
5. **Canonical Pair Storage**: Store pairs as `(min(t, n), max(t, n))` to avoid duplicate entries

---

## References

- Cover, T. M., & Hart, P. E. (1967). Nearest neighbor pattern classification. IEEE transactions on information theory, 13(1), 21-27.
- Figure 2: Structure of four-quadrant indicator and non-intersection indicator
- Spatial Data Continuity (SDC) principle for termination conditions

