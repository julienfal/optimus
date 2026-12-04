#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <deque>
#include <memory>
#include <vector>

// Tight angular-voting loop; the ordering and random references are supplied by Python.
extern "C" void angular_votes(const double* points, const int64_t* order, int count,
                               const int64_t* starts, int repetitions, double sine,
                               uint8_t* output) {
    std::vector<int> votes(count, 0);
    for (int repeat = 0; repeat < repetitions; ++repeat) {
        int start = starts[repeat];
        ++votes[start];
        for (int direction : {-1, 1}) {
            int reference = start;
            for (int i = start + direction; i >= 0 && i < count; i += direction) {
                const double* point = points + 3 * order[i];
                const double* previous = points + 3 * order[reference];
                double dx = point[0] - previous[0];
                double dy = point[1] - previous[1];
                double dz = point[2] - previous[2];
                double distance = std::sqrt(dx*dx + dy*dy + dz*dz);
                if (distance < 1e-9 || dz / distance < sine) {
                    ++votes[i];
                    if (distance > 1.0) reference = i;
                }
            }
        }
    }
    for (int i = 0; i < count; ++i) output[i] = votes[i] * 2 > repetitions;
}

struct Key {
    int x, y, z;
    bool operator==(const Key& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};
struct KeyHash {
    size_t operator()(const Key& key) const {
        size_t hash = std::hash<int>{}(key.x);
        hash ^= std::hash<int>{}(key.y) + 0x9e3779b9 + (hash<<6) + (hash>>2);
        hash ^= std::hash<int>{}(key.z) + 0x9e3779b9 + (hash<<6) + (hash>>2);
        return hash;
    }
};
constexpr int kWidth = 720;
constexpr int kHeight = 180;
constexpr double kPi = 3.14159265358979323846;
constexpr double kTileM = 8.0;

struct MapSample {
    Key key;
    std::array<float, 3> point;
    bool ground;
    int8_t score;  // ground observations minus the others, bounded: one odd scan does not flip it
};
static void observe(MapSample& sample, bool ground) {
    int score = std::clamp(sample.score + (ground ? 1 : -1), -4, 4);
    if (score == 0) score = ground ? 1 : -1;
    sample.score = int8_t(score);
    sample.ground = score > 0;
}
// Evidence of one prediction cell over the sliding window: one slot per scan.
struct Votes {
    std::vector<float> dynamic, stationary;
    std::vector<uint64_t> frames;
    explicit Votes(int window): dynamic(window, 0), stationary(window, 0), frames(window, 0) {}
};
struct Cell {
    Key key;                       // prediction voxel, to reach the neighbouring cells
    uint8_t raw = 0;               // decision from its own evidence, before its neighbours'
    uint16_t still = 0;            // scans of the window that saw it in place
    uint8_t support = 0;           // neighbours found moving in the current scan
    uint64_t support_frame = 0;
    std::array<float, 3> point;
    std::unique_ptr<Votes> votes;  // only cells holding non-ground points vote
    bool ground = true;
    std::vector<MapSample> samples;
    uint8_t label = 0;
    uint8_t latched = 0;           // last decision reached inside a window
    uint64_t seen = 0;
};
struct Tile {
    std::unordered_map<Key, Cell, KeyHash> cells;
    std::unordered_set<Cell*> active;
};
struct ActiveBatch {
    uint64_t frame;
    std::vector<std::pair<Tile*,Cell*>> touched;
};
struct Frame {
    std::vector<float> depth;
    std::array<double, 9> rotation;
    std::array<double, 3> origin;
    uint64_t number;
    double stamp;
};
// 2.5D elevation map in the common frame: fused ground height of each column and
// the top of the static objects standing on it. It is also the ground prior of
// the next scans: a sparse or ambiguous scan is checked against the terrain
// already established by the previous ones.
// Height slices of a column, metres above its ground, for robots of other sizes than the
// single band of `obstacle` (kBodyFloor to `clearance`): a quadruped passes under a table
// top at 0.75 m, the Patrol stops at a cable tray of 0.15 m. Each robot reads the slices
// between what it rolls over and its height (exploration/explore.py, body_obstacle).
constexpr int kSlices = 8;
constexpr float kSliceEdges[kSlices+1] = {0.10f, 0.20f, 0.35f, 0.50f, 0.70f, 1.00f, 1.30f,
                                          1.80f, 2.50f};
struct Elevation {
    float ground = NAN;            // fused terrain height
    float weight = 0;              // ground observations, capped: recent scans dominate
    float top = NAN;               // highest static (label 2) point of the column
    int8_t obstacle = 0;           // evidence that something *stays* in the way of a robot, 0..kObstacleMax
    int8_t live = 0;               // evidence that something stands there now, whatever it is
    float body = NAN;              // height of that evidence, to check later whether it is still there
    uint64_t hit = 0;              // last scan that found something standing there
    float stamp = 0;               // sensor time of the last look at this column, to rank the robots' opinions
    uint64_t seen = 0;
    float since = NAN;             // when the present run of body returns began (s since the map began)
    float last = NAN;              // when the last body return was found (same clock)
    float pending = NAN;           // ground height seen lately that disagrees with `ground`
    float pending_since = 0;       // when it was first observed (same clock)
    uint8_t pending_n = 0;         // scans that agree on it
    uint8_t through = 0;           // scans in a row that saw through this column
    // The same two scores slice by slice (update_slices), and what they need of their own:
    int8_t slice_live[kSlices] = {};
    int8_t slice_stay[kSlices] = {};
    uint8_t slice_through = 0;
    float slice_body = NAN;        // mean height of the sliced returns, for the see-through test
    float slice_since = NAN;       // the run of sliced returns, as `since` and `last`
    float slice_last = NAN;
    uint64_t slice_hit = 0;
};
// What one scan saw of a column near its sensor, for the local map (local_columns).
struct LocalColumn {
    int64_t key;
    float ground;                  // mean height of its ground returns, NaN without any
    uint16_t body;                 // returns at the height of a robot body
    uint8_t slice[kSlices];        // returns in each height slice (at most 255)
};
struct LocalScan {
    std::vector<LocalColumn> columns;
    std::vector<int64_t> cleared;  // columns without a return that this scan saw through
    std::vector<int64_t> slice_cleared;   // the same for the slices
};
static int64_t column_key(double x, double y, double size) {
    return (int64_t(std::floor(x/size)) << 32) ^ (int64_t(std::floor(y/size)) & 0xffffffffLL);
}
struct Cache {
    std::unordered_map<Key, Tile, KeyHash> tiles;
    std::unordered_map<int64_t, Elevation> elevation;
    std::deque<LocalScan> recent;  // the last scans, newest last: all the local map is made of
    // Columns that may hold evidence (some of them no longer do): the only ones the
    // see-through test visits. Before, it looked up every column of a 60 m square at
    // every scan: 58 000 lookups with cells of 0.25 m, 231 000 with cells of 0.125 m.
    std::unordered_set<int64_t> standing;
    double born = NAN;             // sensor time of the first scan of this map
    float clock = 0;               // seconds from then to its last scan
    double elevation_cell;
    double clearance;              // height a robot needs: what hangs higher is not an obstacle
    bool refine;
    size_t promoted = 0, demoted = 0;
    // Sliding window: the scans of the last `seconds`, at most `window` of them.
    // Nothing older takes part in a prediction, whatever the size of the map.
    std::deque<Frame> history;
    std::deque<ActiveBatch> active_batches;
    uint64_t frame = 0;
    uint64_t oldest = 1;
    int window;
    double seconds;
    bool latch;
    bool filter;   // reject flickering evidence (foliage, grass) as motion
    size_t size = 0;
    size_t evaluated = 0;
    size_t active_tiles = 0;
    double voxel;
    double radius;
    double prediction_voxel;
    size_t cells = 0;
    double ratio;
    std::mutex mutex;
    Cache(double v, double r, double threshold, double prediction, int w, double s, bool l, bool f,
          double e, bool g, double c):
        elevation_cell(e), clearance(c), refine(g), window(w), seconds(s), latch(l), filter(f), voxel(v), radius(r),
        prediction_voxel(prediction), ratio(threshold) {}
};

static Key voxel_key(const double* point, double size) {
    return {int(std::floor(point[0]/size)), int(std::floor(point[1]/size)),
            int(std::floor(point[2]/size))};
}
static bool projection(const double* point, int& u, int& v, double& range) {
    range = std::sqrt(point[0]*point[0] + point[1]*point[1] + point[2]*point[2]);
    if (!std::isfinite(range) || range <= 0.1) return false;
    double theta = std::atan2(point[1], point[0]);
    if (theta < 0) theta += 2*kPi;
    u = int(std::floor(theta*kWidth/(2*kPi))) % kWidth;
    double phi = std::acos(std::clamp(point[2]/range, -1.0, 1.0));
    v = std::clamp(int(std::floor(phi*kHeight/kPi)), 0, kHeight-1);
    return true;
}
static Frame make_frame(const double* sensor, int count, const double* rotation,
                        const double* origin, uint64_t number) {
    Frame frame;
    frame.depth.assign(kWidth*kHeight, INFINITY);
    std::copy(rotation, rotation+9, frame.rotation.begin());
    std::copy(origin, origin+3, frame.origin.begin());
    frame.number = number;
    for (int i = 0; i < count; ++i) {
        int u, v;
        double range;
        if (projection(sensor+3*i, u, v, range)) {
            float& pixel = frame.depth[v*kWidth+u];
            pixel = std::min(pixel, float(range));
        }
    }
    return frame;
}
static void vote(Cell& cell, const Frame& frame, double radius, int window, bool fill) {
    double delta[3], sensor[3] = {0,0,0};
    for (int i = 0; i < 3; ++i) delta[i] = cell.point[i]-frame.origin[i];
    double distance2 = delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2];
    if (distance2 > radius*radius) return;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) sensor[i] += frame.rotation[j*3+i]*delta[j];
    }
    int u, v;
    double range;
    if (!projection(sensor, u, v, range) || range >= 80) return;
    float center = frame.depth[v*kWidth+u];
    if (!std::isfinite(center) && fill) {
        // Sparse sensors leave empty rows between two beams: use the closest
        // return of the rows just above and below in the same direction.
        float above = v > 0 ? frame.depth[(v-1)*kWidth+u] : INFINITY;
        float below = v+1 < kHeight ? frame.depth[(v+1)*kWidth+u] : INFINITY;
        center = std::min(above, below);
    }
    if (!std::isfinite(center)) return;
    bool stationary = false, dynamic = false, occluded = false;
    for (int dy = -1; dy <= 1; ++dy) {
        int y = v+dy;
        if (y < 0 || y >= kHeight) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            float depth = frame.depth[y*kWidth+(u+dx+kWidth)%kWidth];
            if (!std::isfinite(depth) || std::abs(depth-center) >= 1.0) continue;
            double gap = range-depth;
            if (std::abs(gap) <= 0.5) stationary = true;
            else if (gap < -0.5) dynamic = true;
            else occluded = true;
        }
    }
    if (!cell.votes) cell.votes = std::make_unique<Votes>(window);
    Votes& votes = *cell.votes;
    int slot = frame.number % window;
    double weight = std::clamp((80-range)/70, 0.0, 1.0);
    votes.frames[slot] = frame.number;
    votes.stationary[slot] = stationary ? weight : 0;
    votes.dynamic[slot] = dynamic && !stationary && !occluded ? weight : 0;
}
// Decision from the scans still inside the window; 0 when they are not enough.
static uint8_t window_label(const Cell& cell, const Cache& cache, int* still = nullptr) {
    if (still) *still = 0;
    if (!cell.votes) return 0;
    const Votes& votes = *cell.votes;
    double dynamic = 0, stationary = 0;
    int evidence = 0, moving = 0, changes = 0, previous = 0;
    // Oldest to newest, so that the order of the observations is known.
    for (uint64_t number = cache.oldest; number <= cache.frame; ++number) {
        int i = number % cache.window;
        if (votes.frames[i] != number) continue;
        if (votes.dynamic[i]+votes.stationary[i] <= 0) continue;
        dynamic += votes.dynamic[i];
        stationary += votes.stationary[i];
        ++evidence;
        int kind = votes.dynamic[i] > 0 ? 2 : 1;
        if (kind == 2) ++moving;
        if (previous && kind != previous) ++changes;
        previous = kind;
    }
    if (still) *still = evidence-moving;
    if (evidence < 3 || dynamic+stationary <= 0) return 0;
    if (dynamic/(dynamic+stationary) <= cache.ratio) return 2;
    if (cache.filter) {
        // An object that arrives or leaves changes the evidence once or twice
        // (free → occupied → free). Leaves and grass are hit or crossed at
        // random from one scan to the next: the evidence keeps alternating.
        if (moving < 2 || changes > 2+evidence/8) return 2;
    }
    return 3;
}
// The window decides while it has evidence. Once the cell has left the window,
// the map keeps its last decision: the final label never needs the whole history.
static void refresh(Cell& cell, const Cache& cache) {
    if (cell.ground) { cell.label = 1; cell.raw = 0; return; }
    int still = 0;
    uint8_t label = window_label(cell, cache, &still);
    cell.raw = label;
    cell.still = uint16_t(still);
    if (label) cell.latched = label;
    cell.label = label || !cache.latch ? label : cell.latched;
}
static Cell* find_cell(Cache& cache, const Key& key) {
    double size = cache.prediction_voxel;
    double centre[3] = {(key.x+.5)*size, (key.y+.5)*size, (key.z+.5)*size};
    auto tile = cache.tiles.find(voxel_key(centre, kTileM));
    if (tile == cache.tiles.end()) return nullptr;
    auto cell = tile->second.cells.find(key);
    return cell == tile->second.cells.end() ? nullptr : &cell->second;
}
// A moving object is a compact group of cells. A cell found moving on its own is
// noise; a neighbour of several moving cells that was never seen in place for
// long (top of a pedestrian against the sky, feet) belongs to the same object.
static void spatial_pass(Cache& cache, const std::vector<Tile*>& tiles) {
    std::vector<Cell*> moving, grown;
    for (Tile* tile : tiles) for (Cell* cell : tile->active) if (cell->raw == 3) moving.push_back(cell);
    for (Cell* cell : moving) {
        int companions = 0;
        for (int dx=-1; dx<=1; ++dx) for (int dy=-1; dy<=1; ++dy) for (int dz=-1; dz<=1; ++dz) {
            if (!dx && !dy && !dz) continue;
            Cell* other = find_cell(cache, {cell->key.x+dx, cell->key.y+dy, cell->key.z+dz});
            if (!other || other->ground) continue;
            if (other->raw == 3) { ++companions; continue; }
            if (other->seen < cache.oldest || (other->raw == 2 && other->still > 8)) continue;
            if (other->support_frame != cache.frame) { other->support_frame = cache.frame; other->support = 0; grown.push_back(other); }
            ++other->support;
        }
        if (!companions) cell->label = cell->latched = 2;
    }
    for (Cell* cell : grown) if (cell->support >= 2) cell->label = cell->latched = 3;
}

extern "C" void* cache_create(double voxel, double radius, double ratio, double prediction,
                              int window, double seconds, int latch, int filter,
                              double elevation_cell, int refine, double clearance) {
    return new Cache(voxel, radius, ratio, prediction, window, seconds, latch != 0, filter != 0,
                     elevation_cell, refine != 0, clearance);
}

// Per-scan ground correction against the fused terrain of the previous scans.
// - promote: a point lying on a well-established terrain is ground, unless its
//   column holds an object body in this scan (feet, wheels, wall base);
// - demote: a "ground" point standing clearly above that terrain (bush top,
//   car roof reached by slope following) is not.
constexpr float kPromote = 0.08f, kDemote = 0.50f, kBodyLow = 0.25f, kBodyHigh = 2.2f;
constexpr float kKnownWeight = 4.0f, kMaxWeight = 25.0f;
static void refine_ground(Cache& cache, const double* points, int count, std::vector<uint8_t>& ground) {
    std::vector<int64_t> keys(count);
    std::vector<float> terrain(count, NAN);
    std::unordered_set<int64_t> body;
    for (int i = 0; i < count; ++i) {
        const double* p = points+3*i;
        keys[i] = column_key(p[0], p[1], cache.elevation_cell);
        auto found = cache.elevation.find(keys[i]);
        if (found == cache.elevation.end() || found->second.weight < kKnownWeight) continue;
        terrain[i] = found->second.ground;
        float above = float(p[2])-terrain[i];
        if (!ground[i] && above > kBodyLow && above < kBodyHigh) body.insert(keys[i]);
    }
    cache.promoted = cache.demoted = 0;
    for (int i = 0; i < count; ++i) {
        if (std::isnan(terrain[i])) continue;
        float above = float(points[3*i+2])-terrain[i];
        if (ground[i] && above > kDemote) { ground[i] = 0; ++cache.demoted; }
        else if (!ground[i] && std::abs(above) <= kPromote && !body.count(keys[i])) { ground[i] = 1; ++cache.promoted; }
    }
}
// Terrain height under a column: its own fused ground, else the mean of the known
// ground within kLocalGroundM (the foot of a wall or a trunk hides its own ground). With
// cells smaller than 0.25 m one column in `step` is read: the same 7×7 lookups.
constexpr double kLocalGroundM = 0.75;
static float local_ground(const Cache& cache, int64_t key) {
    auto own = cache.elevation.find(key);
    if (own != cache.elevation.end() && own->second.weight >= 1) return own->second.ground;
    int cx = int32_t(key >> 32), cy = int32_t(key & 0xffffffffLL);
    int reach = std::max(1, int(std::lround(kLocalGroundM/cache.elevation_cell)));
    int step = std::max(1, reach/3);
    reach = step*(reach/step);
    double sum = 0;
    int n = 0;
    for (int dx = -reach; dx <= reach; dx += step) for (int dy = -reach; dy <= reach; dy += step) {
        auto found = cache.elevation.find((int64_t(cx+dx) << 32) ^ (int64_t(cy+dy) & 0xffffffffLL));
        if (found == cache.elevation.end() || found->second.weight < 1) continue;
        sum += found->second.ground;
        ++n;
    }
    return n ? float(sum/n) : NAN;
}
// Obstacle evidence of a column, for the traversability maps. Two scores, 0..kObstacleMax:
//
// - `live`: what stands there now. A scan that finds returns in the height band of a
//   robot body raises it; a scan that only finds ground there lowers it, so the trace
//   of something that moved away fades in a few scans. Motion labels are deliberately
//   ignored: a trunk wrongly called dynamic must still stop a robot.
// - `obstacle`: what stays there, for the map every robot shares and keeps. A column
//   enters it once returns have been found there for kStayS seconds of sensor time
//   (kStayLongS when the motion detector calls them all dynamic: what does not leave
//   its column for that long is not moving, whatever it was called): a car, a
//   pedestrian or another robot passing by never stays that long in one column, and
//   leaves nothing. Once in, the column follows the rule of `live`: a wall seen from
//   afar, one scan out of three, must not wear away. Before this rule every passage
//   was written on the map, and was only erased if a robot happened to see the ground
//   there again: after a few minutes the roads of the demo were lined with obstacles
//   that did not exist (3 Dec 2026).
constexpr int kObstacleMax = 8;
constexpr float kBodyFloor = 0.20f;
constexpr float kStayS = 2.0f;             // returns for that long: it stays
constexpr float kStayLongS = 6.0f;         // ... when all of them are called dynamic
// A wall seen from a moving robot is not touched at every scan (the rays fall beside
// its column one scan out of two or three): the run goes on through such gaps. With
// 1 s a quarter of the wall columns never entered the map (3 Dec 2026).
constexpr float kRunGapS = 3.0f;           // without a return for that long, the run starts over
// Within kBlindM ground returns cannot clear a column (the LiDAR does not see the
// ground there): being seen through once is enough. Farther away rays also pass
// through foliage, and a tree must not blink in and out: a column is only cleared
// when nothing has been found there for kQuietScans scans, and when that many scans
// in a row have seen through it. One scan proves nothing at that distance: a ray is
// only known to the half degree, and the one that skims a wall seen end-on lands far
// behind it. It only takes the two or three rays beside it, which do hit the wall,
// to be missing from one scan for the wall to look gone. Nothing raises the evidence
// again, since no ray falls in those columns from there: a robot parked in line with
// a facade took 35 cells off the buildings in 2 min 30 (3 Dec 2026).
constexpr double kSeeThroughM = 30.0, kBlindM = 3.0;
constexpr uint64_t kQuietScans = 4;
// The local map only looks this far from the sensor, and this many scans back at most.
constexpr double kLocalReachM = 16.0;
constexpr size_t kLocalScansMost = 60;
// What the scan says of `point` (world frame): 1 when it has returns clearly behind it
// in its direction and none at its range (nothing stands there any more), -1 when a
// return lies at that place or in front of it, 0 when no ray went that way.
static int seen_through(const Frame& frame, const double* point) {
    double delta[3], sensor[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) delta[i] = point[i]-frame.origin[i];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) sensor[i] += frame.rotation[j*3+i]*delta[j];
    int u, v;
    double range;
    if (!projection(sensor, u, v, range)) return 0;
    bool beyond = false;
    for (int dy = -1; dy <= 1; ++dy) {
        int y = v+dy;
        if (y < 0 || y >= kHeight) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            float depth = frame.depth[y*kWidth+(u+dx+kWidth)%kWidth];
            if (!std::isfinite(depth)) continue;
            if (depth < range+0.6) return -1;      // something at, or in front of, that place
            beyond = true;
        }
    }
    return beyond ? 1 : 0;
}
// Ground height of a column from one more scan (`mean` of its ground returns), `now`
// seconds after the map began.
// The terrain does not move: an observation that agrees with the fused height is
// averaged into it; one that does not is another surface, kept aside as `pending`.
// - lower than the fused height: the real ground shows under what had been taken for
//   it (the roof of a car that has left, a bush). Two scans that agree are enough.
// - higher: it may be something passing. It only becomes the ground once it has been
//   seen for kRaiseS, with no glimpse of anything lower meanwhile.
// - no height known yet: taken at once when it continues the terrain known around the
//   column (the map grows as before), or while the map is younger than kSettleS (it has
//   nothing to compare with); alone or standing out of the terrain, it waits kSettleS.
//   Where the LiDAR does not see the ground (beyond 15 m, between two rings) the side
//   of a passing car is the lowest thing in sight and is called ground.
// Before this rule the low returns of passing cars were averaged into the terrain,
// which rose by up to a metre where a robot could not see the real ground again: the
// map filled with slopes that did not exist (3 Dec 2026).
constexpr float kGroundStep = 0.15f;       // farther than this from the fused height: another surface
constexpr float kSettleS = 2.0f, kRaiseS = 4.0f, kForgetS = 15.0f;
static void fuse_ground(const Cache& cache, int64_t key, Elevation& cell, float mean, float now) {
    bool known = !std::isnan(cell.ground);
    if (known && std::abs(mean-cell.ground) <= kGroundStep) {
        cell.weight = std::min(cell.weight+1, kMaxWeight);
        cell.ground += (mean-cell.ground)/cell.weight;
        if (cell.pending_n && cell.pending > cell.ground) cell.pending_n = 0;   // what was above has gone
        return;
    }
    bool expired = cell.pending_n && (now < cell.pending_since || now-cell.pending_since > kForgetS);
    if (cell.pending_n && !expired && std::abs(mean-cell.pending) <= kGroundStep) {
        cell.pending += (mean-cell.pending)/float(cell.pending_n+1);
        if (cell.pending_n < 255) ++cell.pending_n;
    } else if (!cell.pending_n || expired || mean < cell.pending) {
        cell.pending = mean;
        cell.pending_n = 1;
        cell.pending_since = now;
    } else {
        return;                    // above the surface being considered: not the ground
    }
    if (known) {
        bool lower = cell.pending < cell.ground;
        if (cell.pending_n < 2 || (!lower && now-cell.pending_since < kRaiseS)) return;
    } else if ((now-cell.pending_since < kSettleS || cell.pending_n < 2) && now >= kSettleS) {
        float around = local_ground(cache, key);
        if (std::isnan(around) || std::abs(cell.pending-around) > 2*kGroundStep) return;
    }
    cell.ground = cell.pending;
    cell.weight = std::min(float(cell.pending_n), kMaxWeight);
    cell.pending_n = 0;
}
// What one scan found in a column.
struct ColumnSum {
    double z = 0; int n = 0;           // ground returns: sum of heights, number
    float ground_low = NAN;            // the lowest of them
    float top = NAN;                   // highest static return
    int body = 0, still = 0;           // returns in the single band, those not called dynamic
    double body_z = 0;
    float base = NAN; bool based = false;   // local ground, once looked up
    float slice_base = NAN;            // the ground the slices are measured from (slice_base)
    int slice[kSlices] = {};           // returns in each height slice
    int sliced = 0;                    // their number
    double slice_z = 0;
    Elevation* cell = nullptr;         // the column of the map (pointers to elements of an
                                       // unordered_map survive its rehashing)
};
// The ground the slices of a column are measured from: the lowest of `own` and of the
// ground kSliceBaseM around it. A low object seen from afar is taken for the ground (a
// LiDAR on a hall floor allows the ground to rise with the range) and lifts the ground of
// its own column: measured from there, a cable tray of 0.15 m stood 0.06 m high and
// stopped nobody (3 Dec 2026). Eight lookups, on a ring.
constexpr double kSliceBaseM = 0.5;
// What stood lower than this above the ground (mean height of its returns) is only
// cleared by being seen through farther than kBlindM (update_slices, update_elevation).
constexpr float kSeenOverM = 0.35f;
static float slice_base(const Cache& cache, int64_t key, float own) {
    int cx = int32_t(key >> 32), cy = int32_t(key & 0xffffffffLL);
    int reach = std::max(1, int(std::lround(kSliceBaseM/cache.elevation_cell)));
    float lowest = own;
    for (int dx = -reach; dx <= reach; dx += reach) for (int dy = -reach; dy <= reach; dy += reach) {
        if (!dx && !dy) continue;
        auto found = cache.elevation.find((int64_t(cx+dx) << 32) ^ (int64_t(cy+dy) & 0xffffffffLL));
        if (found == cache.elevation.end() || found->second.weight < 1 || std::isnan(found->second.ground)) continue;
        if (std::isnan(lowest) || found->second.ground < lowest) lowest = found->second.ground;
    }
    return lowest;
}
// A non-ground return of height z in the slices. Without any ground nearby its height
// above the ground is unknown: below the sensor's own height it counts in every slice, an
// obstacle for every robot, as it does for the single band.
static void count_slices(ColumnSum& sum, double z, double sensor_z) {
    int first = 0, last = kSlices-1;
    if (std::isnan(sum.slice_base)) {
        if (z >= sensor_z+0.3) return;
    } else {
        double above = z-sum.slice_base;
        if (above < kSliceEdges[0] || above >= kSliceEdges[kSlices]) return;
        first = int(std::upper_bound(kSliceEdges, kSliceEdges+kSlices+1, float(above))-kSliceEdges)-1;
        last = first;
    }
    for (int k = first; k <= last; ++k) ++sum.slice[k];
    ++sum.sliced;
    sum.slice_z += z;
}
// The floor around the sensor: the median of the ground known on a lattice of kFloorStepM
// within kFloorReachM of the column (cx, cy) it stands in; NaN with fewer than kFloorLeast
// heights. For the columns of the blind disc with no ground within kSliceBaseM: a robot that
// has not moved since its map began knows no ground closer than its lowest ring reaches
// (2.76 m for the Patrol).
constexpr double kFloorReachM = 4.5, kFloorStepM = 0.5;
constexpr size_t kFloorLeast = 8;
static float floor_around(const Cache& cache, int cx, int cy) {
    int step = std::max(1, int(std::lround(kFloorStepM/cache.elevation_cell)));
    int reach = step*int(kFloorReachM/kFloorStepM);
    std::vector<float> heights;
    for (int dx = -reach; dx <= reach; dx += step) for (int dy = -reach; dy <= reach; dy += step) {
        auto found = cache.elevation.find((int64_t(cx+dx) << 32) ^ (int64_t(cy+dy) & 0xffffffffLL));
        if (found == cache.elevation.end() || found->second.weight < 1 || std::isnan(found->second.ground)) continue;
        heights.push_back(found->second.ground);
    }
    if (heights.size() < kFloorLeast) return NAN;
    std::nth_element(heights.begin(), heights.begin()+heights.size()/2, heights.end());
    return heights[heights.size()/2];
}
static bool has_slices(const Elevation& cell) {
    for (int k = 0; k < kSlices; ++k) if (cell.slice_live[k] > 0 || cell.slice_stay[k] > 0) return true;
    return false;
}
// The slices follow the rules of `live` and `obstacle`, slice by slice, with what a low
// object needs. A LiDAR a few metres away touches it with one ring at a time, a few
// returns per column one scan in two, and the ground beside it lies in the same column;
// closer than 2.2 m (the Patrol) no ring reaches it at all. Under the rules of the single
// band a cable tray of 0.15 m never reached the threshold, and the map had forgotten it
// by the time the robot drove onto it (3 Dec 2026). So:
// - `slice_live`: up where this scan has returns at their height; down when the scan
//   found nothing but ground in the column and nothing has been found in its slices for
//   kQuietScans scans;
// - `slice_stay`: enters after a run of sliced returns in the column (any slice) of
//   kStayS, whatever the motion detector called them (a low object swept by one ring
//   after another looks as if it arrived). Ground returns lower it only where what stood
//   was high (kSeenOverM) and when they lie at the floor, below the first slice: the
//   floor beside a cable tray, in its column, is seen while no ring reaches the tray,
//   and its top seen from afar is called ground. Being seen through also lowers it
//   (update_elevation), and another robot's look (elevation_clear).
// Before the floor rule, `slice_stay` ignored ground returns altogether: someone who had
// stood 2 s in front of a parked Patrol stayed on its map after leaving (3 Dec 2026).
static void update_slices(Elevation& cell, const ColumnSum& sum, float now, uint64_t frame) {
    bool stays = false;
    if (sum.sliced) {
        if (std::isnan(cell.slice_since) || now < cell.slice_last || now-cell.slice_last > kRunGapS)
            cell.slice_since = now;
        cell.slice_last = now;
        stays = now-cell.slice_since >= kStayS;
    }
    bool ground_only = sum.sliced == 0 && sum.n > 0 && frame-cell.slice_hit >= kQuietScans;
    bool high = cell.slice_body-sum.slice_base >= kSeenOverM;          // false when unknown
    bool floor_seen = ground_only && high && sum.ground_low-sum.slice_base < kSliceEdges[0];
    for (int k = 0; k < kSlices; ++k) {
        int rise = sum.slice[k] >= 2 ? 3 : sum.slice[k];
        if (rise) {
            cell.slice_live[k] = int8_t(std::min(cell.slice_live[k]+rise, kObstacleMax));
            if (cell.slice_stay[k] > 0 || stays)
                cell.slice_stay[k] = int8_t(std::min(cell.slice_stay[k]+rise, kObstacleMax));
        } else if (ground_only) {
            cell.slice_live[k] = int8_t(std::max(cell.slice_live[k]-1, 0));
            if (floor_seen) cell.slice_stay[k] = int8_t(std::max(cell.slice_stay[k]-1, 0));
        }
    }
    if (!sum.sliced) return;
    float mean = float(sum.slice_z/sum.sliced);
    cell.slice_body = std::isnan(cell.slice_body) ? mean : 0.7f*cell.slice_body+0.3f*mean;
    cell.slice_hit = frame;
    cell.slice_through = 0;
}
// The rays of a scan by direction, for rays_through: where each return lies seen from the
// sensor (horizontal range, slope of the ray) and whether it is ground.
struct Ray { float azimuth, range, slope; bool ground; };
constexpr int kRayBins = 720;                  // half a degree
struct Rays {
    std::vector<Ray> rays;                     // bin after bin
    std::array<int, kRayBins+1> first;         // rays[first[b]] .. rays[first[b+1]-1]: bin b
    bool built = false;
};
static int ray_bin(double azimuth) {
    int bin = int(std::floor((azimuth+kPi)*kRayBins/(2*kPi)));
    return ((bin % kRayBins)+kRayBins) % kRayBins;
}
static void build_rays(Rays& out, const double* points, int count, const uint8_t* ground,
                       const double* origin) {
    out.built = true;
    out.first.fill(0);
    std::vector<Ray> all;
    std::vector<int> bins;
    all.reserve(size_t(count));
    bins.reserve(size_t(count));
    for (int i = 0; i < count; ++i) {
        double dx = points[3*i]-origin[0], dy = points[3*i+1]-origin[1];
        double range = std::hypot(dx, dy);
        if (!(range > 0.3)) continue;          // NaN too
        double azimuth = std::atan2(dy, dx);
        all.push_back({float(azimuth), float(range), float((points[3*i+2]-origin[2])/range), ground[i] != 0});
        bins.push_back(ray_bin(azimuth));
        ++out.first[size_t(bins.back())+1];
    }
    for (int b = 0; b < kRayBins; ++b) out.first[size_t(b)+1] += out.first[size_t(b)];
    std::vector<int> next(out.first.begin(), out.first.end()-1);
    out.rays.resize(all.size());
    for (size_t i = 0; i < all.size(); ++i) out.rays[size_t(next[size_t(bins[i])]++)] = all[i];
}
// What stood low inside the blind disc (under kSeenOverM) is not judged on the depth
// image: a pixel is 1 degree, the ray taken for the one aimed at it passes over it. It is
// judged on the rays themselves. A ray that enters the middle of the column (px, py)
// between `lowest` and `highest` (the lowest slice that holds something, the mean height of
// what was found) would have stopped on what stood there; if its return lies clearly
// beyond the column, nothing stands there any more. Higher, it passes over; lower, it may
// pass under (a rail). → the number of such rays, or -1 when one of them stops in the
// column or just in front of it on something that is not ground (it is still there, or its
// returns fell in the column next door this time).
// Where no ray passes that low (closer than 2 m for a slice of 0.10-0.20 m under the
// Patrol's lowest ring) nothing is ever proved, and the trace stays, as before.
constexpr int kThroughRays = 2;
constexpr double kThroughBeyondM = 0.1;        // past the far side of the column by this much
static int rays_through(const Rays& rays, const double* origin, double px, double py,
                        double size, double lowest, double highest) {
    double ex = px-origin[0], ey = py-origin[1];
    double reach = std::hypot(ex, ey), inner = 0.4*size;
    if (reach < 2*size) return 0;
    double centre = std::atan2(ey, ex), half = std::atan2(inner, reach);
    int from = int(std::floor((centre-half+kPi)*kRayBins/(2*kPi)));
    int to = int(std::floor((centre+half+kPi)*kRayBins/(2*kPi)));
    int through = 0;
    for (int b = from; b <= to; ++b) {
        size_t bin = size_t(((b % kRayBins)+kRayBins) % kRayBins);
        for (int i = rays.first[bin]; i < rays.first[bin+1]; ++i) {
            const Ray& ray = rays.rays[size_t(i)];
            if (std::abs(std::remainder(double(ray.azimuth)-centre, 2*kPi)) > half) continue;
            double entry = origin[2]+double(ray.slope)*(reach-inner);
            if (entry < lowest || entry > highest) continue;
            if (ray.range >= reach+0.5*size+kThroughBeyondM) ++through;
            else if (!ray.ground && ray.range > reach-size) return -1;
        }
    }
    return through;
}
// One more look at a column with evidence and no return in this scan: true when the scan
// clears it (seen through, see kQuietScans), counting the scans in a row in `through`.
static bool clears(const Frame& frame, const double* point, uint8_t& through, uint64_t hit,
                   uint64_t now, bool blind) {
    int verdict = seen_through(frame, point);
    if (verdict < 0) through = 0;
    if (verdict <= 0) return false;
    if (through < 255) ++through;
    return blind || (now-hit >= kQuietScans && through >= kQuietScans);
}
static void update_elevation(Cache& cache, const double* points, int count, const uint8_t* ground,
                             const uint8_t* labels, const double* origin, const Frame& frame) {
    if (std::isnan(cache.born) || frame.stamp < cache.born) cache.born = frame.stamp;
    float stamp = float(frame.stamp);              // the time the other robots know
    // Seconds since this map began, for the durations below: exact in a float whatever
    // the origin of the sensor's clock (a date in seconds only has 2 minutes of
    // resolution in a float).
    float now = cache.clock = float(frame.stamp-cache.born);
    std::unordered_map<int64_t, ColumnSum> scan;
    scan.reserve(size_t(count)/4+16);
    std::vector<ColumnSum*> sums(count);
    // Consecutive returns of a ring often fall in the same column: one lookup for them.
    int64_t previous_key = 0;
    ColumnSum* previous = nullptr;
    for (int i = 0; i < count; ++i) {
        const double* p = points+3*i;
        int64_t key = column_key(p[0], p[1], cache.elevation_cell);
        if (!previous || key != previous_key) { previous = &scan[key]; previous_key = key; }
        ColumnSum& sum = *previous;
        sums[i] = previous;
        if (ground[i]) {
            sum.z += p[2];
            ++sum.n;
            if (std::isnan(sum.ground_low) || p[2] < sum.ground_low) sum.ground_low = float(p[2]);
        }
        else if (labels[i] == 2 && (std::isnan(sum.top) || p[2] > sum.top)) sum.top = float(p[2]);
    }
    for (auto& entry : scan) {
        Elevation& cell = cache.elevation[entry.first];
        ColumnSum& sum = entry.second;
        sum.cell = &cell;
        if (sum.n) fuse_ground(cache, entry.first, cell, float(sum.z/sum.n), now);
        if (!std::isnan(sum.top) && (std::isnan(cell.top) || sum.top > cell.top)) cell.top = sum.top;
        cell.seen = cache.frame;
        cell.stamp = stamp;
    }
    for (int i = 0; i < count; ++i) {
        if (ground[i]) continue;
        ColumnSum& sum = *sums[i];
        if (!sum.based) {
            const double* p = points+3*i;
            int64_t key = column_key(p[0], p[1], cache.elevation_cell);
            sum.base = local_ground(cache, key);
            sum.slice_base = slice_base(cache, key, sum.base);
            sum.based = true;
        }
        float z = float(points[3*i+2]);
        bool still = labels[i] != 3;
        // Without any ground nearby, what lies below the sensor's own height counts.
        bool body = std::isnan(sum.base) ? z < origin[2]+0.3
                                         : z-sum.base > kBodyFloor && z-sum.base < cache.clearance;
        if (body) { ++sum.body; sum.body_z += z; if (still) ++sum.still; }
        count_slices(sum, z, origin[2]);
    }
    double size = cache.elevation_cell;
    int cx = int(std::floor(origin[0]/size)), cy = int(std::floor(origin[1]/size));
    cache.recent.emplace_back();
    LocalScan& local = cache.recent.back();
    int local_reach = int(kLocalReachM/size);
    for (auto& entry : scan) {
        Elevation& cell = *entry.second.cell;
        ColumnSum& sum = entry.second;
        int change = sum.body >= 2 ? 3 : sum.body == 1 ? 1 : sum.n ? -1 : 0;
        cell.live = int8_t(std::clamp(int(cell.live)+change, 0, kObstacleMax));
        if (sum.body) {
            if (std::isnan(cell.since) || now < cell.last || now-cell.last > kRunGapS) cell.since = now;
            cell.last = now;
            float run = now-cell.since;
            if (cell.obstacle > 0 || (run >= kStayS && sum.still) || run >= kStayLongS)
                cell.obstacle = int8_t(std::min(int(cell.obstacle)+(sum.body >= 2 ? 3 : 1), kObstacleMax));
        } else if (sum.n) {
            cell.obstacle = int8_t(std::max(int(cell.obstacle)-1, 0));
        }
        if (sum.body) {
            float mean = float(sum.body_z/sum.body);
            cell.body = std::isnan(cell.body) ? mean : 0.7f*cell.body+0.3f*mean;
            cell.hit = cache.frame;
            cell.through = 0;
        }
        if (sum.n && !sum.based && has_slices(cell)) {   // ground only: is it the floor?
            sum.base = local_ground(cache, entry.first);
            sum.slice_base = slice_base(cache, entry.first, sum.base);
            sum.based = true;
        }
        update_slices(cell, sum, now, cache.frame);
        if (sum.body || sum.sliced) cache.standing.insert(entry.first);
        int dx = int32_t(entry.first >> 32)-cx, dy = int32_t(entry.first & 0xffffffffLL)-cy;
        if (std::abs(dx) <= local_reach && std::abs(dy) <= local_reach && (sum.n || sum.body || sum.sliced)) {
            LocalColumn column{entry.first, sum.n ? float(sum.z/sum.n) : NAN,
                               uint16_t(std::min(sum.body, 65535)), {}};
            for (int k = 0; k < kSlices; ++k) column.slice[k] = uint8_t(std::min(sum.slice[k], 255));
            local.columns.push_back(column);
        }
    }
    // Seen through: the ground under what passed close to the robot is inside the
    // LiDAR's blind disc and never comes back as a ground return. An obstacle
    // without any return in this scan fades when a ray crosses its place and
    // lands clearly farther. Only the columns that hold evidence are visited.
    int reach = int(kSeeThroughM/size);
    float floor_near = NAN;            // floor_around the sensor, looked up at the first need
    bool floor_looked_up = false;
    Rays rays;                         // the rays of this scan by direction, at the first need
    for (auto it = cache.standing.begin(); it != cache.standing.end();) {
        int64_t key = *it;
        auto found = cache.elevation.find(key);
        if (found == cache.elevation.end()) { it = cache.standing.erase(it); continue; }
        Elevation& cell = found->second;
        bool single = cell.obstacle > 0 || cell.live > 0;
        bool sliced = has_slices(cell);
        if (!single && !sliced) { it = cache.standing.erase(it); continue; }
        ++it;
        int dx = int32_t(key >> 32)-cx, dy = int32_t(key & 0xffffffffLL)-cy;
        if (std::abs(dx) > reach || std::abs(dy) > reach) continue;
        auto touched = scan.find(key);
        const ColumnSum* sum = touched == scan.end() ? nullptr : &touched->second;
        bool blind = (dx*dx+dy*dy)*size*size < kBlindM*kBlindM;
        bool near = std::abs(dx) <= local_reach && std::abs(dy) <= local_reach;
        double point[3] = {(cx+dx+.5)*size, (cy+dy+.5)*size, cell.body};
        if (single && !std::isnan(cell.body) && !(sum && sum->body)
            && clears(frame, point, cell.through, cell.hit, cache.frame, blind)) {
            cell.obstacle = int8_t(std::max(0, cell.obstacle-2));
            cell.live = int8_t(std::max(0, cell.live-2));
            cell.stamp = stamp;
            if (near) local.cleared.push_back(key);
        }
        // Within kBlindM only for what stood high: the ray aimed at something low passes
        // over it and lands on the floor behind (a pixel of the depth image is 1 degree:
        // 5 cm at 3 m), which proves nothing. With no ground known under it nor around
        // it, "high" is measured from the floor around the sensor: without that, whoever
        // had stood 2 s beside a robot that had not moved yet stayed on its map for good
        // (six such columns behind the parked Patrol closed its way out, 4 Dec 2026).
        point[2] = cell.slice_body;
        bool checkable = !blind;
        float base = NAN;
        if (sliced && blind && !std::isnan(cell.slice_body)) {
            base = slice_base(cache, key, cell.ground);
            if (std::isnan(base)) {
                if (!floor_looked_up) { floor_near = floor_around(cache, cx, cy); floor_looked_up = true; }
                base = floor_near;
            }
            checkable = cell.slice_body-base >= kSeenOverM;
        }
        bool untouched = !(sum && sum->sliced);
        bool gone = false;
        if (sliced && checkable && !std::isnan(cell.slice_body) && untouched) {
            gone = clears(frame, point, cell.slice_through, cell.slice_hit, cache.frame, blind);
        } else if (sliced && blind && !std::isnan(base) && untouched
                   && cache.frame-cell.slice_hit >= kQuietScans) {
            // What stood low, inside the blind disc: the rays themselves (rays_through).
            if (!rays.built) build_rays(rays, points, count, ground, origin);
            int lowest = 0;
            while (lowest < kSlices-1 && cell.slice_live[lowest] <= 0 && cell.slice_stay[lowest] <= 0) ++lowest;
            gone = rays_through(rays, origin, point[0], point[1], size, double(base)+kSliceEdges[lowest],
                                cell.slice_body) >= kThroughRays;
        }
        if (gone) {
            for (int k = 0; k < kSlices; ++k) {
                cell.slice_live[k] = int8_t(std::max(0, cell.slice_live[k]-2));
                cell.slice_stay[k] = int8_t(std::max(0, cell.slice_stay[k]-2));
            }
            cell.stamp = stamp;
            if (near) local.slice_cleared.push_back(key);
        }
    }
    while (cache.recent.size() > kLocalScansMost) cache.recent.pop_front();
}
extern "C" void cache_destroy(void* handle) { delete static_cast<Cache*>(handle); }

extern "C" void cache_update(void* handle, const double* points, const double* sensor,
                              const uint8_t* input_ground, int count, const double* rotation,
                              const double* origin, double stamp, uint8_t* labels,
                              uint64_t* metrics) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    std::vector<uint8_t> ground(input_ground, input_ground+count);
    if (cache.refine) refine_ground(cache, points, count, ground);
    Frame frame = make_frame(sensor, count, rotation, origin, ++cache.frame);
    frame.stamp = stamp;
    cache.evaluated = 0;
    cache.active_tiles = 0;
    // Slide the window: forget the scans older than `seconds`, and keep at most
    // `window` scans including this one so that each owns a distinct vote slot.
    while (!cache.history.empty() && (int(cache.history.size()) >= cache.window
            || cache.history.front().stamp < stamp-cache.seconds
            || cache.history.front().stamp > stamp)) {
        cache.history.pop_front();
    }
    cache.oldest = cache.history.empty() ? cache.frame : cache.history.front().number;
    while (!cache.active_batches.empty() && cache.active_batches.front().frame < cache.oldest) {
        for (const auto& entry : cache.active_batches.front().touched) {
            Cell& cell = *entry.second;
            if (cell.seen < cache.oldest) {
                refresh(cell, cache);
                entry.first->active.erase(&cell);
                // Its decision is made and kept (`latched`); the evidence it came from
                // has left the window and is released. Kept, it was 2 kB a cell for
                // ever: 2 GB for three robots after a quarter of an hour of demo.
                cell.votes.reset();
            }
        }
        cache.active_batches.pop_front();
    }
    ActiveBatch touched{cache.frame,{}};
    // Query only nearby hash tiles. Distant map tiles are never scanned for prediction.
    Key low = {int(std::floor((origin[0]-cache.radius)/kTileM)),
               int(std::floor((origin[1]-cache.radius)/kTileM)),
               int(std::floor((origin[2]-cache.radius)/kTileM))};
    Key high = {int(std::floor((origin[0]+cache.radius)/kTileM)),
                int(std::floor((origin[1]+cache.radius)/kTileM)),
                int(std::floor((origin[2]+cache.radius)/kTileM))};
    std::vector<Tile*> selected;
    for (int x=low.x; x<=high.x; ++x) for (int y=low.y; y<=high.y; ++y) {
        for (int z=low.z; z<=high.z; ++z) {
            auto tile = cache.tiles.find({x,y,z});
            if (tile != cache.tiles.end() && !tile->second.active.empty()) selected.push_back(&tile->second);
        }
    }
    cache.active_tiles = selected.size();
    size_t evaluated = 0;
    #pragma omp parallel for num_threads(4) schedule(dynamic,1) reduction(+:evaluated)
    for (int i=0; i<int(selected.size()); ++i) {
        for (Cell* cell : selected[i]->active) {
            vote(*cell, frame, cache.radius, cache.window, cache.filter);
            refresh(*cell, cache);
            ++evaluated;
        }
    }
    cache.evaluated = evaluated;
    // Geometry is kept at fine resolution; only the coarser prediction cell
    // carries temporal votes. Every scan point gets the cached prediction.
    std::vector<Cell*> owner(count);
    std::vector<uint8_t> on_ground(count);
    for (int i=0; i<count; ++i) {
        const double* point = points+3*i;
        Tile& tile = cache.tiles[voxel_key(point, kTileM)];
        Key prediction_key = voxel_key(point, cache.prediction_voxel);
        auto existing = tile.cells.find(prediction_key);
        if (existing == tile.cells.end()) {
            Cell cell;
            cell.key = prediction_key;
            for (int j=0; j<3; ++j) cell.point[j] = point[j];
            existing = tile.cells.emplace(prediction_key, std::move(cell)).first;
            ++cache.cells;
        }
        Cell& cell = existing->second;
        bool newly_visible = cell.seen < cache.oldest;
        if ((cell.ground || newly_visible) && !ground[i]) {
            cell.ground = false;
            // The first non-ground observation is the physical reference for
            // this prediction cell, independent from its ground geometry.
            for (int j=0; j<3; ++j) cell.point[j] = point[j];
            for (const Frame& previous : cache.history) vote(cell, previous, cache.radius, cache.window, cache.filter);
            vote(cell, frame, cache.radius, cache.window, cache.filter);
        }
        Key key = voxel_key(point, cache.voxel);
        auto sample = std::find_if(cell.samples.begin(), cell.samples.end(),
                                  [&](const MapSample& item) { return item.key == key; });
        bool is_ground = ground[i];
        if (sample == cell.samples.end()) {
            MapSample item{key, {float(point[0]),float(point[1]),float(point[2])}, is_ground,
                           int8_t(is_ground ? 1 : -1)};
            cell.samples.push_back(item);
            ++cache.size;
        } else {
            observe(*sample, is_ground);
            is_ground = sample->ground;
        }
        if (!cell.ground) {
            bool activated = tile.active.insert(&cell).second;
            if (activated || cell.seen != cache.frame) touched.touched.push_back({&tile,&cell});
        }
        cell.seen = cache.frame;
        refresh(cell, cache);
        owner[i] = &cell;
        on_ground[i] = is_ground;
    }
    if (cache.filter) {
        std::vector<Tile*> nearby;
        for (int x=low.x; x<=high.x; ++x) for (int y=low.y; y<=high.y; ++y) {
            for (int z=low.z; z<=high.z; ++z) {
                auto tile = cache.tiles.find({x,y,z});
                if (tile != cache.tiles.end() && !tile->second.active.empty()) nearby.push_back(&tile->second);
            }
        }
        spatial_pass(cache, nearby);
    }
    for (int i=0; i<count; ++i) labels[i] = on_ground[i] ? 1 : owner[i]->label;
    update_elevation(cache, points, count, on_ground.data(), labels, origin, frame);
    cache.active_batches.push_back(std::move(touched));
    cache.history.push_back(std::move(frame));
    metrics[6] = cache.history.size();
    metrics[7] = uint64_t(std::max(0.0, stamp-cache.history.front().stamp)*1000);
    metrics[0] = cache.size;
    metrics[1] = cache.evaluated;
    metrics[2] = cache.active_tiles;
    metrics[3] = cache.frame;
    metrics[4] = cache.tiles.size();
    metrics[5] = cache.cells;
    metrics[8] = cache.promoted;
    metrics[9] = cache.demoted;
    metrics[10] = cache.elevation.size();
}

// Elevation map rows: column x index, y index, ground height, top of static objects
// (NaN when unknown).
extern "C" size_t elevation_size(void* handle) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    return cache.elevation.size();
}
// Mean fused ground height within `radius` of each (x, y); NaN when no ground is known.
extern "C" void elevation_ground(void* handle, const double* xy, int count, double radius, float* output) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    double size = cache.elevation_cell;
    int reach = int(std::ceil(radius/size));
    for (int i = 0; i < count; ++i) {
        int cx = int(std::floor(xy[2*i]/size)), cy = int(std::floor(xy[2*i+1]/size));
        double sum = 0;
        int n = 0;
        for (int dx = -reach; dx <= reach; ++dx) for (int dy = -reach; dy <= reach; ++dy) {
            auto found = cache.elevation.find((int64_t(cx+dx) << 32) ^ (int64_t(cy+dy) & 0xffffffffLL));
            if (found == cache.elevation.end() || found->second.weight < 2 || std::isnan(found->second.ground)) continue;
            sum += found->second.ground;
            ++n;
        }
        output[i] = n ? float(sum/n) : NAN;
    }
}
extern "C" size_t elevation_snapshot(void* handle, float* output, size_t capacity) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    size_t index = 0;
    for (const auto& entry : cache.elevation) {
        if (index >= capacity) break;
        float* row = output+4*index++;
        row[0] = float(int32_t(entry.first >> 32));
        row[1] = float(int32_t(entry.first & 0xffffffffLL));
        row[2] = entry.second.ground;
        row[3] = entry.second.top;
    }
    return index;
}

extern "C" size_t cache_size(void* handle) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    return cache.size;
}
extern "C" size_t cache_snapshot(void* handle, float* output, size_t capacity,
                                 uint64_t* counts) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    size_t index = 0;
    std::fill(counts, counts+4, 0);
    for (const auto& tile : cache.tiles) for (const auto& pair : tile.second.cells) {
        const Cell& cell = pair.second;
        uint8_t prediction = cell.ground ? 1 : cell.label;
        // A second opinion from the elevation map: where the ground is well known
        // and no obstacle evidence is left, what was recorded at body height is
        // the trace of something that has gone, whatever the votes concluded
        // (a car that waited, the edge of a pedestrian, a path walked every lap).
        float clear_above = NAN, clear_below = NAN;
        if (!cell.ground && prediction != 3) {
            auto column = cache.elevation.find(column_key(cell.point[0], cell.point[1], cache.elevation_cell));
            if (column != cache.elevation.end() && column->second.obstacle == 0 && column->second.live == 0
                && column->second.weight >= 6) {
                clear_above = column->second.ground+0.05f;      // wheels and feet included
                clear_below = column->second.ground+float(cache.clearance);
            }
        }
        for (const MapSample& sample : cell.samples) {
            if (index >= capacity) return index;
            uint8_t label = sample.ground ? 1 : prediction;
            if (label != 1 && sample.point[2] > clear_above && sample.point[2] < clear_below) label = 3;
            for (int k=0; k<3; ++k) output[4*index+k] = sample.point[k];
            output[4*index+3] = label;
            ++counts[label];
            ++index;
        }
    }
    return index;
}

// Restore geometry only. Historical motion labels without their observations
// are intentionally unknown until the live cache receives fresh evidence.
extern "C" void cache_import(void* handle, const float* points, size_t count) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    for (size_t i=0; i<count; ++i) {
        double point[3] = {points[4*i],points[4*i+1],points[4*i+2]};
        Tile& tile = cache.tiles[voxel_key(point, kTileM)];
        Key coarse = voxel_key(point, cache.prediction_voxel);
        auto existing = tile.cells.find(coarse);
        if (existing == tile.cells.end()) {
            Cell cell;
            cell.key = coarse;
            for (int j=0; j<3; ++j) cell.point[j] = point[j];
            existing = tile.cells.emplace(coarse, std::move(cell)).first;
            ++cache.cells;
        }
        Cell& cell = existing->second;
        bool ground = points[4*i+3] == 1;
        if (cell.ground && !ground) {
            cell.ground = false;
            for (int j=0; j<3; ++j) cell.point[j] = point[j];
        }
        Key fine = voxel_key(point, cache.voxel);
        auto sample = std::find_if(cell.samples.begin(),cell.samples.end(),
                                  [&](const MapSample& item){return item.key == fine;});
        if (sample == cell.samples.end()) {
            cell.samples.push_back({fine,{float(point[0]),float(point[1]),float(point[2])},ground,
                                    int8_t(ground ? 1 : -1)});
            ++cache.size;
        }
    }
}

// Traversability inputs, seven floats per column: x index, y index, ground height
// (NaN when unknown), ground observations, obstacle evidence (0..8), top, and the
// sensor time of the last look at the column.
// A row has kColumnFields values: the nine above, then the slices whose evidence of what
// stays reaches `score` (bit k for slice k), those whose evidence of what stands there now
// does, and how long ago this robot last found returns in a slice (inf: never).
constexpr int kColumnFields = 12;
static float slice_mask(const int8_t* evidence, int score) {
    int mask = 0;
    for (int k = 0; k < kSlices; ++k) if (evidence[k] >= score) mask |= 1 << k;
    return float(mask);
}
extern "C" size_t elevation_columns(void* handle, int score, float* output, size_t capacity) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    size_t index = 0;
    for (const auto& entry : cache.elevation) {
        if (index >= capacity) break;
        float* row = output+kColumnFields*index++;
        row[0] = float(int32_t(entry.first >> 32));
        row[1] = float(int32_t(entry.first & 0xffffffffLL));
        row[2] = entry.second.ground;
        row[3] = entry.second.weight;
        row[4] = float(entry.second.obstacle);
        row[5] = entry.second.top;
        row[6] = entry.second.stamp;
        row[7] = float(entry.second.live);
        // How long ago this robot last found something standing there, in its own time.
        row[8] = std::isnan(entry.second.last) ? INFINITY : std::max(0.0f, cache.clock-entry.second.last);
        row[9] = slice_mask(entry.second.slice_stay, score);
        row[10] = slice_mask(entry.second.slice_live, score);
        row[11] = std::isnan(entry.second.slice_last) ? INFINITY
                                                      : std::max(0.0f, cache.clock-entry.second.slice_last);
    }
    return index;
}

// The local map of a robot: what its last `scans` scans alone say of the columns
// around it, and nothing of what the map has piled up before. Rows of kLocalFields:
// column x index, y index, ground height (NaN when none of these scans saw the ground
// there), scans that saw that ground, obstacle evidence 0..kObstacleMax, scans that found
// something standing there, then the slices (bit k for slice k) where these scans have
// evidence of at least `score` from two scans or more, and those where any of them found
// returns.
// - evidence: the rule of `live` (body returns raise it, ground alone lowers it, being
//   seen through lowers it faster), started from nothing at the oldest of these scans,
//   and the same slice by slice;
// - ground: the lowest height these scans agree on (a scan that takes the top of
//   something for the ground does not raise it).
constexpr int kLocalFields = 8;
extern "C" size_t local_columns(void* handle, int scans, int score, float* output, size_t capacity) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    struct Seen {
        float low = INFINITY; double sum = 0; int n = 0, looks = 0, score = 0, hits = 0;
        int slice_score[kSlices] = {}, slice_hits[kSlices] = {};
        size_t slice_last = 0;         // the last of these scans with sliced returns, plus one
    };
    std::unordered_map<int64_t, Seen> seen;
    size_t first = cache.recent.size() > size_t(std::max(scans, 0)) ? cache.recent.size()-size_t(scans) : 0;
    for (size_t index = first; index < cache.recent.size(); ++index) {
        const LocalScan& scan = cache.recent[index];
        for (const LocalColumn& column : scan.columns) {
            Seen& cell = seen[column.key];
            bool ground = !std::isnan(column.ground);
            if (ground) { cell.low = std::min(cell.low, column.ground); ++cell.looks; }
            int change = column.body >= 2 ? 3 : column.body == 1 ? 1 : ground ? -1 : 0;
            cell.score = std::clamp(cell.score+change, 0, kObstacleMax);
            if (column.body) ++cell.hits;
            bool sliced = false;
            for (int k = 0; k < kSlices; ++k) sliced = sliced || column.slice[k];
            // As update_slices: ground alone lowers the slices after kQuietScans without returns.
            bool quiet = cell.slice_last == 0 || index+1-cell.slice_last >= kQuietScans;
            if (sliced) cell.slice_last = index+1;
            for (int k = 0; k < kSlices; ++k) {
                int found = column.slice[k];
                int slice_change = found >= 2 ? 3 : found == 1 ? 1 : (ground && !sliced && quiet) ? -1 : 0;
                cell.slice_score[k] = std::clamp(cell.slice_score[k]+slice_change, 0, kObstacleMax);
                if (found) ++cell.slice_hits[k];
            }
        }
        for (int64_t key : scan.cleared) {
            auto found = seen.find(key);
            if (found != seen.end()) found->second.score = std::max(0, found->second.score-2);
        }
        for (int64_t key : scan.slice_cleared) {
            auto found = seen.find(key);
            if (found == seen.end()) continue;
            for (int k = 0; k < kSlices; ++k)
                found->second.slice_score[k] = std::max(0, found->second.slice_score[k]-2);
        }
    }
    for (size_t index = first; index < cache.recent.size(); ++index)
        for (const LocalColumn& column : cache.recent[index].columns) {
            if (std::isnan(column.ground)) continue;
            Seen& cell = seen[column.key];
            if (column.ground <= cell.low+kGroundStep) { cell.sum += column.ground; ++cell.n; }
        }
    size_t index = 0;
    for (const auto& entry : seen) {
        if (index >= capacity) break;
        const Seen& cell = entry.second;
        float* row = output+kLocalFields*index++;
        row[0] = float(int32_t(entry.first >> 32));
        row[1] = float(int32_t(entry.first & 0xffffffffLL));
        row[2] = cell.n ? float(cell.sum/cell.n) : NAN;
        row[3] = float(cell.looks);
        row[4] = float(cell.score);
        row[5] = float(cell.hits);
        int standing = 0, hit = 0;
        for (int k = 0; k < kSlices; ++k) {
            if (cell.slice_score[k] >= score && cell.slice_hits[k] >= 2) standing |= 1 << k;
            if (cell.slice_hits[k]) hit |= 1 << k;
        }
        row[6] = float(standing);
        row[7] = float(hit);
    }
    return index;
}
// Upper bound of the rows local_columns can return.
extern "C" size_t local_size(void* handle) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    size_t total = 0;
    for (const LocalScan& scan : cache.recent) total += scan.columns.size();
    return total;
}

// Exact Euclidean distance transform, in cells: for each cell the distance to the nearest
// cell where `mask` is 0 (0 there), as scipy.ndimage.distance_transform_edt(mask) gives
// it; inf where there is none. Felzenszwalb and Huttenlocher's separable algorithm: a
// sweep along each column, then the lower envelope of parabolas along each row. SciPy's
// computes the nearest cell itself as well: with cells of 0.125 m, five of its transforms
// were 40 % of a planning cycle (3 Dec 2026).
extern "C" void grid_edt(const uint8_t* mask, int height, int width, float* output) {
    const float far = INFINITY;
    std::vector<float> column(size_t(height)*size_t(width));
    // Along each column: distance² to the nearest zero of the same column.
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int j = 0; j < width; ++j) {
        float last = far;
        for (int i = 0; i < height; ++i) {
            last = mask[size_t(i)*width+j] ? last+1 : 0;
            column[size_t(i)*width+j] = last;
        }
        last = far;
        for (int i = height-1; i >= 0; --i) {
            last = mask[size_t(i)*width+j] ? last+1 : 0;
            float& d = column[size_t(i)*width+j];
            d = std::min(d, last);
            d = std::isinf(d) ? far : d*d;
        }
    }
    // Along each row: d(x)² = min over q of (x-q)² + column(q), for the cells q that have a
    // zero in their column, by the lower envelope of their parabolas.
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int i = 0; i < height; ++i) {
        std::vector<int> v(width);
        std::vector<float> z(width+1);
        const float* f = column.data()+size_t(i)*width;
        float* out = output+size_t(i)*width;
        int k = -1;
        for (int q = 0; q < width; ++q) {
            if (std::isinf(f[q])) continue;
            float s = -far;
            while (k >= 0) {
                int p = v[k];
                s = ((f[q]+float(q)*q)-(f[p]+float(p)*p))/float(2*(q-p));
                if (s > z[k]) break;
                --k;
            }
            if (k < 0) s = -far;
            ++k;
            v[k] = q;
            z[k] = s;
        }
        if (k < 0) {
            for (int x = 0; x < width; ++x) out[x] = far;
            continue;
        }
        z[k+1] = far;
        int at = 0;
        for (int x = 0; x < width; ++x) {
            while (z[at+1] < float(x)) ++at;
            float dx = float(x-v[at]);
            out[x] = std::sqrt(dx*dx+f[v[at]]);
        }
    }
}

// Shortest paths on a cost grid (8-connected), for the exploration planner.
// cost[i] > 0 multiplies the length of the steps through cell i; anything else
// (0, negative, NaN, inf) is impassable. A diagonal step needs both of its side
// cells free: no cutting corners around an obstacle. dist is inf where unreachable.
extern "C" void grid_dijkstra(const float* cost, int height, int width, int start,
                              float* dist, int32_t* parent) {
    int size = height*width;
    std::fill(dist, dist+size, INFINITY);
    std::fill(parent, parent+size, -1);
    auto open = [&](int i) { return cost[i] > 0 && std::isfinite(cost[i]); };
    if (start < 0 || start >= size) return;
    using Item = std::pair<float, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
    dist[start] = 0;
    queue.push({0, start});
    const int dx[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    while (!queue.empty()) {
        auto [d, i] = queue.top();
        queue.pop();
        if (d > dist[i]) continue;
        int x = i % width, y = i / width;
        float here = open(i) ? cost[i] : 1.0f;   // the start may sit on a blocked cell
        for (int k = 0; k < 8; ++k) {
            int nx = x+dx[k], ny = y+dy[k];
            if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
            int j = ny*width+nx;
            if (!open(j)) continue;
            if (k >= 4 && (!open(y*width+nx) || !open(ny*width+x))) continue;
            float step = (k >= 4 ? 1.41421356f : 1.0f)*0.5f*(here+cost[j]);
            if (d+step < dist[j]) { dist[j] = d+step; parent[j] = i; queue.push({d+step, j}); }
        }
    }
}

// Does a scan agree with the map it is about to join? Read-only.
//   out[0] ground points in columns whose ground is well established,
//   out[1] those more than 25 cm off that ground (vertical disagreement);
//   out[2] body-height returns in columns the map knows (as obstacle or as ground),
//   out[3] those standing on clear ground with no known obstacle within a cell
//          (horizontal disagreement: a wall where there was none).
// A robot whose frame has jumped (simulator reset, odometry restarted) scores
// high; inserting its scans would stack a shifted copy of the world.
extern "C" void cache_check(void* handle, const double* points, const uint8_t* ground, int count,
                            uint64_t* out) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    std::fill(out, out+4, 0);
    double size = cache.elevation_cell;
    for (int i = 0; i < count; ++i) {
        const double* p = points+3*i;
        int cx = int(std::floor(p[0]/size)), cy = int(std::floor(p[1]/size));
        auto found = cache.elevation.find((int64_t(cx) << 32) ^ (int64_t(cy) & 0xffffffffLL));
        if (found == cache.elevation.end()) continue;
        const Elevation& cell = found->second;
        if (ground[i]) {
            if (cell.weight < 6) continue;
            ++out[0];
            if (std::abs(float(p[2])-cell.ground) > 0.25f) ++out[1];
            continue;
        }
        if (cell.obstacle > 0 || cell.live > 0) { ++out[2]; continue; }
        float above = float(p[2])-cell.ground;
        if (cell.weight < 6 || above <= 0.25f || above >= cache.clearance) continue;
        ++out[2];
        bool near = false;
        for (int dx = -1; dx <= 1 && !near; ++dx) for (int dy = -1; dy <= 1 && !near; ++dy) {
            auto other = cache.elevation.find((int64_t(cx+dx) << 32) ^ (int64_t(cy+dy) & 0xffffffffLL));
            near = other != cache.elevation.end() && (other->second.obstacle > 0 || other->second.live > 0);
        }
        if (!near) ++out[3];
    }
}

// Columns of another frame brought into this cache (a map moved after its robot
// was realigned): metric x, y, ground, weight, evidence of what stays, top, stamp,
// evidence of what stands there now (and a ninth value that is not kept), then the two
// slice masks of elevation_columns (a slice in a mask comes back with full evidence)
// and a twelfth value that is not kept.
extern "C" void elevation_import(void* handle, const float* rows, size_t count) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    for (size_t i = 0; i < count; ++i) {
        const float* row = rows+kColumnFields*i;
        int64_t key = column_key(row[0], row[1], cache.elevation_cell);
        Elevation& cell = cache.elevation[key];
        cell.stamp = std::max(cell.stamp, row[6]);
        if (!std::isnan(row[2]) && row[3] > cell.weight) { cell.ground = row[2]; cell.weight = row[3]; }
        cell.obstacle = int8_t(std::max(int(cell.obstacle), int(row[4])));
        cell.live = int8_t(std::max(int(cell.live), int(row[7])));
        if (!std::isnan(row[5]) && (std::isnan(cell.top) || row[5] > cell.top)) cell.top = row[5];
        if ((cell.obstacle > 0 || cell.live > 0) && std::isnan(cell.body) && !std::isnan(row[5])) cell.body = row[5];
        int stay = int(row[9]), live = int(row[10]);
        for (int k = 0; k < kSlices; ++k) {
            if (stay & (1 << k)) cell.slice_stay[k] = kObstacleMax;
            if (live & (1 << k)) cell.slice_live[k] = kObstacleMax;
        }
        if (has_slices(cell) && std::isnan(cell.slice_body) && !std::isnan(row[5])) cell.slice_body = row[5];
        if (cell.obstacle > 0 || cell.live > 0 || has_slices(cell)) cache.standing.insert(key);
    }
}

// Another robot has looked at these columns (x index, y index) more recently and
// found them clear: drop the obstacle evidence kept here, as of `stamp`.
extern "C" void elevation_clear(void* handle, const int32_t* cells, size_t count, float stamp) {
    Cache& cache = *static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    for (size_t i = 0; i < count; ++i) {
        auto found = cache.elevation.find((int64_t(cells[2*i]) << 32) ^ (int64_t(cells[2*i+1]) & 0xffffffffLL));
        if (found == cache.elevation.end() || found->second.stamp >= stamp) continue;
        found->second.obstacle = 0;
        for (int k = 0; k < kSlices; ++k) found->second.slice_stay[k] = 0;
        found->second.stamp = stamp;
    }
}

// ---- Routes of a car-like robot (exploration/car_planner.py) ------------------------------
// Hybrid A* over the explorer's cost map: the state is a pose of the centre of the rear axle
// (x, y, heading), the moves are short arcs, forward or backward, straight or steered. In
// Python the same search took about 100 µs a pose (1.8 s for a hard route on a laptop); here
// 2.6 µs, which pays for arcs half as long, five curvatures instead of three and a cost on
// steering changes: routes that a car can follow as they are (3 Dec 2026).

namespace {

struct CarSettings {
    double step_m;            // length of one arc
    int checks;               // poses checked along one arc
    int bins;                 // headings that count as the same pose
    int side_levels;          // curvatures on each side of straight (1: straight and full lock only)
    double max_curvature;     // 1 / turning radius
    double axle_to_centre;    // from the rear axle to the middle of the robot
    double reverse_cost;      // a metre backwards costs this many metres forwards
    double turn_cost;         // a metre at full lock costs this many straight ones
    double gear_cost_m;       // a change of direction is worth this many metres
    double steer_cost_m;      // turning the wheels from straight to full lock is worth this many metres
    int max_expansions;       // poses expanded before the search gives up
    double weight;            // > 1: what is left counts more than what is done (faster, a little longer)
};

struct CarNode {
    double x, y, yaw;
    float travelled;          // cost from the start, in weighted metres
    int32_t parent;
    int8_t gear, level;       // how the pose was reached: 1 / -1 (0 at the start), curvature level
    bool closed;
};

struct CarGrid {
    const float* cost;
    const float* to_goal;
    int height, width;
    double cell;
    int x0, y0;
    bool index(double x, double y, int& row, int& column) const {
        row = int(std::floor(y/cell))-y0;
        column = int(std::floor(x/cell))-x0;
        return row >= 0 && row < height && column >= 0 && column < width;
    }
};

void car_arc_end(double& x, double& y, double& yaw, double curvature, double distance) {
    if (std::fabs(curvature) < 1e-9) {
        x += distance*std::cos(yaw);
        y += distance*std::sin(yaw);
        return;
    }
    double turned = yaw+distance*curvature;
    x += (std::sin(turned)-std::sin(yaw))/curvature;
    y -= (std::cos(turned)-std::cos(yaw))/curvature;
    yaw = turned;
}

// Highest cost under the centres of the body's circles; 0 when one is on a cell without a cost.
float car_body_cost(const CarGrid& grid, double x, double y, double yaw, const double* offsets, int circles) {
    double c = std::cos(yaw), s = std::sin(yaw);
    float highest = 0;
    for (int k = 0; k < circles; ++k) {
        int row, column;
        if (!grid.index(x+offsets[k]*c, y+offsets[k]*s, row, column)) return 0;
        float value = grid.cost[size_t(row)*grid.width+column];
        if (!(value > 0)) return 0;
        highest = std::max(highest, value);
    }
    return highest;
}

// Poses that count as the same one: same square of `key_cell`, same heading bin (256 at most).
// The square is half an arc wide whatever the cell of the map: every arc leaves it, and a
// map of 0.25 m cells is searched as finely as one of 0.125 m.
uint64_t car_pose_key(double x, double y, double yaw, double key_cell, int bins) {
    const double two_pi = 6.283185307179586;
    double turn = std::fmod(yaw, two_pi);
    if (turn < 0) turn += two_pi;
    uint64_t bin = uint64_t(turn/two_pi*bins) % bins;
    uint64_t kx = uint64_t(int64_t(std::floor(x/key_cell))) & 0xffffff;
    uint64_t ky = uint64_t(int64_t(std::floor(y/key_cell))) & 0xffffff;
    return (((ky << 24) | kx) << 8) | bin;
}

}  // namespace

// cost, to_goal: [height x width], row = y; `to_goal` is grid_dijkstra's distance from the goal,
// in cells. start: x, y, yaw of the rear axle and the curvature being steered. goal: x, y,
// tolerance (the middle of the robot must come that close). values: CarSettings, in order.
// route: rows of (x, y, yaw, gear). Returns the number of poses, 0 without a route;
// *expanded: poses expanded.
extern "C" int car_route(const float* cost, const float* to_goal, int height, int width, double cell,
                         int x0, int y0, const double* start, const double* goal,
                         const double* offsets, int circles, const double* values,
                         float* route, int capacity, int* expanded) {
    CarSettings set{values[0], int(values[1]), int(values[2]), int(values[3]), values[4], values[5],
                    values[6], values[7], values[8], values[9], int(values[10]), values[11]};
    CarGrid grid{cost, to_goal, height, width, cell, x0, y0};
    std::vector<CarNode> nodes;
    std::unordered_map<uint64_t, int32_t> best;       // pose key → its cheapest node so far
    typedef std::pair<float, int32_t> Entry;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
    const float inf = std::numeric_limits<float>::infinity();
    auto remaining = [&](double x, double y, double yaw) -> float {
        int row, column;
        if (!grid.index(x+set.axle_to_centre*std::cos(yaw), y+set.axle_to_centre*std::sin(yaw), row, column)) return inf;
        return grid.to_goal[size_t(row)*width+column]*float(cell);
    };
    *expanded = 0;
    int level = int(std::lround(start[3]/set.max_curvature*set.side_levels));
    level = std::max(-set.side_levels, std::min(set.side_levels, level));
    int row, column;
    if (!grid.index(start[0], start[1], row, column)) return 0;
    float left = remaining(start[0], start[1], start[2]);
    if (!std::isfinite(left)) return 0;
    nodes.push_back(CarNode{start[0], start[1], start[2], 0, -1, 0, int8_t(level), false});
    const double key_cell = set.step_m/2;
    best[car_pose_key(start[0], start[1], start[2], key_cell, set.bins)] = 0;
    heap.push({left, 0});
    int32_t found = -1;
    while (!heap.empty() && *expanded < set.max_expansions) {
        int32_t index = heap.top().second;
        heap.pop();
        if (nodes[index].closed) continue;
        nodes[index].closed = true;
        const CarNode node = nodes[index];
        double centre_x = node.x+set.axle_to_centre*std::cos(node.yaw);
        double centre_y = node.y+set.axle_to_centre*std::sin(node.yaw);
        if (std::hypot(centre_x-goal[0], centre_y-goal[1]) <= goal[2]) { found = index; break; }
        ++*expanded;
        for (int gear = 1; gear >= -1; gear -= 2) {
            bool same_gear = node.gear == gear || node.gear == 0;
            for (int next = -set.side_levels; next <= set.side_levels; ++next) {
                double curvature = set.max_curvature*next/set.side_levels;
                double x = node.x, y = node.y, yaw = node.yaw;
                float total = 0;
                bool allowed = true;
                for (int check = 1; check <= set.checks && allowed; ++check) {
                    x = node.x, y = node.y, yaw = node.yaw;
                    car_arc_end(x, y, yaw, curvature, gear*set.step_m*check/set.checks);
                    float value = car_body_cost(grid, x, y, yaw, offsets, circles);
                    allowed = value > 0;
                    total += value;
                }
                if (!allowed || !grid.index(x, y, row, column)) continue;
                double step = set.step_m*total/set.checks;
                if (gear < 0) step *= set.reverse_cost;
                step *= 1+(set.turn_cost-1)*std::abs(next)/set.side_levels;
                // stopped to change gear, the wheels are set anew: only steering on the move costs
                if (same_gear) step += set.steer_cost_m*std::abs(next-node.level)/set.side_levels;
                else step += set.gear_cost_m;
                float travelled = node.travelled+float(step);
                uint64_t key = car_pose_key(x, y, yaw, key_cell, set.bins);
                auto known = best.find(key);
                if (known != best.end()) {
                    const CarNode& other = nodes[known->second];
                    if (other.closed || other.travelled <= travelled) continue;
                }
                left = remaining(x, y, yaw);
                if (!std::isfinite(left)) continue;
                int32_t id = int32_t(nodes.size());
                nodes.push_back(CarNode{x, y, yaw, travelled, index, int8_t(gear), int8_t(next), false});
                best[key] = id;
                heap.push({travelled+float(set.weight)*left, id});
            }
        }
    }
    if (found < 0) return 0;
    std::vector<int32_t> chain;
    for (int32_t index = found; index >= 0; index = nodes[index].parent) chain.push_back(index);
    int count = int(chain.size());
    if (count > capacity) return 0;
    for (int k = 0; k < count; ++k) {
        const CarNode& node = nodes[chain[count-1-k]];
        float* out = route+4*k;
        out[0] = float(node.x), out[1] = float(node.y), out[2] = float(node.yaw), out[3] = node.gear;
    }
    return count;
}
