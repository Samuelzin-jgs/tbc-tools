/************************************************************************

    chromadeflicker.cpp

    tbc-chroma-decoder - Colourisation filter for ld-decode

    This file is part of tbc-tools.

    tbc-tools is free software: you can redistribute it and/or
    modify it under the terms of the GNU General Public License as
    published by the Free Software Foundation, either version 3 of the
    License, or (at your option) any later version.

************************************************************************/

#include "chromadeflicker.h"

#include <QMap>
#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace ChromaDeflicker {

namespace {

using cplx = std::complex<double>;

// The TBCs are sampled at 4 x fsc, so the subcarrier is a quarter of the sample rate and
// x[n] - x[n+2], x[n+1] - x[n+3] are its in-phase and quadrature parts (DC cancels)
cplx demod(const quint16 *x, qint32 groups)
{
    cplx sum = 0.0;
    for (qint32 k = 0; k < groups; k++, x += 4) {
        sum += cplx(static_cast<double>(x[0]) - x[2], static_cast<double>(x[1]) - x[3]);
    }
    return sum;
}

bool isFourFsc(const TbcMetaData::VideoParameters &vp)
{
    double fsc = 0.0;
    switch (vp.system) {
    case NTSC: fsc = 315.0e6 / 88.0; break;
    case PAL: fsc = 4433618.75; break;
    case PAL_M: fsc = 5.0e6 * (63.0 / 88.0) * (909.0 / 910.0); break;
    default: return false;   // SECAM has no subcarrier phase to fix
    }
    return vp.sampleRate > 0.0 && std::abs(vp.sampleRate / (4.0 * fsc) - 1.0) < 0.01;
}

// PAL alternates the V axis from line to line, and its decoders average a line with the next, so
// a phase error that is the same on every line cancels out of the decoded picture (becoming only
// a small loss of saturation). What shows as a hue error is a phase error of opposite sign on the
// two kinds of line. The burst tells them apart: from a line to the next it steps by 0 degrees one
// way and 180 the other (a quarter-cycle advance plus or minus its swing). Returns true when the
// even lines of the field are the ones followed by a 0 degree step.
bool evenLinesFirst(const quint16 *field, const TbcMetaData::VideoParameters &vp, qint32 lines)
{
    const qint32 w = vp.fieldWidth;
    const qint32 b0 = vp.colourBurstStart + 4, b1 = vp.colourBurstEnd - 4;
    if (b1 - b0 < 8) return true;
    double sum = 0.0;
    cplx prev = demod(field + static_cast<qsizetype>(lines / 12) * w + b0, (b1 - b0) / 4);
    for (qint32 y = lines / 12; y + 1 < lines - 4; y++) {
        const cplx next = demod(field + static_cast<qsizetype>(y + 1) * w + b0, (b1 - b0) / 4);
        const double step = (next * std::conj(prev)).real();
        sum += y % 2 == 0 ? step : -step;
        prev = next;
    }
    return sum >= 0.0;
}

constexpr qint32 kBlock = 36;   // samples per chroma block (9 subcarrier cycles)

Grid makeGrid(const SourceVideo::Data &data, const TbcMetaData::VideoParameters &vp)
{
    Grid g;
    const qint32 w = vp.fieldWidth;
    const qint32 l0 = vp.fieldHeight / 12, l1 = vp.fieldHeight - 5;
    const qint32 b0 = vp.colourBurstStart + 4, b1 = vp.colourBurstEnd - 4;
    const qint32 x0 = vp.activeVideoStart + 16, x1 = vp.activeVideoEnd - 20;
    if (b1 - b0 < 8 || x1 - x0 < kBlock || data.size() < static_cast<qsizetype>(w) * vp.fieldHeight) return g;
    g.lines = l1 - l0;
    g.blocks = (x1 - x0) / kBlock;
    g.c.resize(static_cast<size_t>(g.lines) * g.blocks);
    const bool evenFirst = evenLinesFirst(data.constData(), vp, vp.fieldHeight);
    for (qint32 y = 0; y < g.lines; y++) {
        // Seen as the decoder sees it: the other kind of line mirrored, so a hue error reads the
        // same on both and a phase error common to both cancels
        const bool mirror = vp.system != NTSC && ((y + l0) % 2 == 0) != evenFirst;
        const quint16 *line = data.constData() + static_cast<qsizetype>(y + l0) * w;
        const cplx burst = demod(line + b0, (b1 - b0) / 4);
        const double bm = std::abs(burst);
        for (qint32 b = 0; b < g.blocks; b++) {
            const cplx p = demod(line + x0 + b * kBlock, kBlock / 4);
            const cplx v = bm > 0.0 ? p * std::conj(burst) / bm : cplx(0.0);
            g.c[static_cast<size_t>(y) * g.blocks + b] = mirror ? std::conj(v) : v;
        }
    }
    return g;
}

// Hue change (degrees) from field a to field b over the blocks with clear colour in both, or NaN.
// logLevel, if given, gets the log of the chroma level of b over a on the same blocks.
double hueChange(const Grid &a, const Grid &b, double *logLevel = nullptr)
{
    if (a.c.empty() || a.c.size() != b.c.size()) return NAN;
    std::vector<double> mags;
    mags.reserve(a.c.size());
    for (const cplx &v : a.c) mags.push_back(std::abs(v));
    std::vector<double> sorted = mags;
    const size_t k = sorted.size() * 7 / 10;
    std::nth_element(sorted.begin(), sorted.begin() + k, sorted.end());
    const double threshold = sorted[k];
    cplx sum = 0.0;
    double levelA = 0.0, levelB = 0.0;
    qint32 used = 0;
    for (size_t i = 0; i < a.c.size(); i++) {
        if (mags[i] > threshold && std::abs(b.c[i]) > 0.3 * threshold) {
            sum += b.c[i] * std::conj(a.c[i]);
            levelA += mags[i];
            levelB += std::abs(b.c[i]);
            used++;
        }
    }
    if (used < 50 || std::abs(sum) == 0.0) return NAN;
    if (logLevel) *logLevel = std::log(levelB / levelA);
    return std::arg(sum) * 180.0 / M_PI;
}

double median(std::vector<double> v)
{
    const size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    return v[mid];
}

} // namespace

QVector<double> measure(SourceVideo &video, const TbcMetaData &metaData, qint32 maxPairs)
{
    const TbcMetaData::VideoParameters &vp = metaData.getVideoParameters();
    if (!isFourFsc(vp)) return {};
    const qint32 fields = std::min(metaData.getNumberOfFields(), video.getNumberOfAvailableFields());
    if (fields < 8) return {};

    // Fields two apart have the same parity and the same lines, so their burst-referenced chroma
    // only differs by the picture's motion and by the hue error of each field phase
    QMap<QPair<qint32, qint32>, std::vector<double>> changes;
    qint32 maxPhase = 0;
    const qint32 pairs = std::min(maxPairs, fields - 2);
    for (qint32 i = 0; i < pairs; i++) {
        const qint32 f = 1 + static_cast<qint32>((static_cast<qint64>(i) * (fields - 2)) / pairs);
        const qint32 pa = metaData.getField(f).fieldPhaseID;
        const qint32 pb = metaData.getField(f + 2).fieldPhaseID;
        if (pa < 1 || pb < 1) continue;
        const double h = hueChange(makeGrid(video.getVideoField(f), vp), makeGrid(video.getVideoField(f + 2), vp));
        if (std::isnan(h)) continue;
        changes[{pa, pb}].push_back(h);
        maxPhase = std::max({maxPhase, pa, pb});
    }
    if (maxPhase == 0) return {};

    // Least squares for one error per phase: theta[b] - theta[a] = median change a -> b,
    // each group of phases that are linked this way averaging to zero
    struct Edge { qint32 a, b; double h, weight; };
    std::vector<Edge> edges;
    for (auto it = changes.cbegin(); it != changes.cend(); ++it) {
        if (it.value().size() < 5) continue;
        edges.push_back({it.key().first, it.key().second, median(it.value()), static_cast<double>(it.value().size())});
    }
    if (edges.empty()) return {};
    QVector<double> theta(maxPhase + 1, 0.0);
    for (qint32 iter = 0; iter < 500; iter++) {
        for (qint32 p = 1; p <= maxPhase; p++) {
            double num = 0.0, den = 0.0;
            for (const Edge &e : edges) {
                if (e.b == p) { num += e.weight * (theta[e.a] + e.h); den += e.weight; }
                if (e.a == p) { num += e.weight * (theta[e.b] - e.h); den += e.weight; }
            }
            if (den > 0.0) theta[p] = num / den;
        }
    }
    // Zero mean in each linked group (found by walking the edges)
    QVector<qint32> group(maxPhase + 1, -1);
    qint32 groups = 0;
    for (qint32 p = 1; p <= maxPhase; p++) {
        if (group[p] >= 0) continue;
        group[p] = groups;
        bool grew = true;
        while (grew) {
            grew = false;
            for (const Edge &e : edges) {
                if (group[e.a] == groups && group[e.b] < 0) { group[e.b] = groups; grew = true; }
                if (group[e.b] == groups && group[e.a] < 0) { group[e.a] = groups; grew = true; }
            }
        }
        groups++;
    }
    for (qint32 gi = 0; gi < groups; gi++) {
        double sum = 0.0;
        qint32 n = 0;
        for (qint32 p = 1; p <= maxPhase; p++) if (group[p] == gi) { sum += theta[p]; n++; }
        for (qint32 p = 1; p <= maxPhase; p++) if (group[p] == gi) theta[p] -= sum / n;
    }
    return theta;
}

void rotateField(SourceVideo::Data &field, const TbcMetaData::VideoParameters &vp, double degrees, double gain)
{
    const qint32 w = vp.fieldWidth;
    const qint32 lines = w > 0 ? static_cast<qint32>(field.size() / w) : 0;
    // A gain only for a chroma-only TBC (no sync: it sits at the 32767 offset), where it scales the
    // chroma alone; in a composite signal it would scale the luma detail too
    if (gain != 1.0 && lines > 0) {
        double s = 0.0;
        for (qint32 y = lines / 4; y < lines * 3 / 4; y++) s += field[static_cast<qsizetype>(y) * w + 20];
        if (s / (lines * 3 / 4 - lines / 4) < 24000.0) gain = 1.0;
    }
    if ((degrees == 0.0 && gain == 1.0) || !isFourFsc(vp)) return;
    // Active picture only: the burst stays as it is, since the decoders lock to it
    const qint32 x0 = std::max(vp.colourBurstEnd + 2, vp.activeVideoStart - 8);
    const qint32 x1 = std::min(w - 1, vp.activeVideoEnd + 8);
    if (x1 - x0 < 8) return;
    // With the subcarrier at fs/4, (x[n-1] - x[n+1]) / 2 is the chroma shifted by 90 degrees,
    // so x cos t + q sin t delays its phase by t, which turns the demodulated phase by +t
    // Opposite turns on the two kinds of line (see evenLinesFirst): that is what moves the decoded hue
    const double c = gain * std::cos(degrees * M_PI / 180.0), s0 = gain * std::sin(degrees * M_PI / 180.0);
    const bool evenFirst = evenLinesFirst(field.constData(), vp, lines);
    std::vector<double> line(x1 - x0 + 2);
    for (qint32 y = 0; y < lines; y++) {
        const double s = vp.system == NTSC || (y % 2 == 0) == evenFirst ? s0 : -s0;   // NTSC has no V switch
        quint16 *d = field.data() + static_cast<qsizetype>(y) * w;
        double mean = 0.0;
        for (qint32 n = x0 - 1; n <= x1; n++) {
            line[n - x0 + 1] = d[n];
            mean += d[n];
        }
        mean /= (x1 - x0 + 2);
        for (qint32 n = x0; n < x1; n++) {
            const double x = line[n - x0 + 1] - mean;
            const double q = (line[n - x0] - line[n - x0 + 2]) / 2.0;
            d[n] = static_cast<quint16>(std::clamp(std::lround(mean + x * c + q * s), 0L, 65535L));
        }
    }
}

double correctionFor(const QVector<double> &errors, qint32 fieldPhaseID)
{
    if (fieldPhaseID < 1 || fieldPhaseID >= errors.size()) return 0.0;
    return -errors[fieldPhaseID];
}

const Grid &FieldStabiliser::grid(SourceVideo &video, const TbcMetaData::VideoParameters &vp, qint32 fieldNumber)
{
    auto it = cache.find(fieldNumber);
    if (it != cache.end()) return it->second;
    // Forget fields far from where we are (callers only look 4 fields around the one they need)
    if (cache.size() > 96) {
        for (auto i = cache.begin(); i != cache.end();) i = std::abs(i->first - fieldNumber) > 40 ? cache.erase(i) : std::next(i);
    }
    return cache.emplace(fieldNumber, makeGrid(video.getVideoField(fieldNumber), vp)).first->second;
}

double FieldStabiliser::correction(SourceVideo &video, const TbcMetaData &metaData, const QVector<double> &phaseErrors,
                                   qint32 fieldNumber, double *gain)
{
    if (gain) *gain = 1.0;
    const qint32 fields = std::min(metaData.getNumberOfFields(), video.getNumberOfAvailableFields());
    if (phaseErrors.isEmpty() || fieldNumber < 1 || fieldNumber > fields) return 0.0;
    const TbcMetaData::VideoParameters &vp = metaData.getVideoParameters();
    auto phaseCorrection = [&](qint32 f) { return correctionFor(phaseErrors, metaData.getField(f).fieldPhaseID); };
    const double base = phaseCorrection(fieldNumber);
    const Grid &g = grid(video, vp, fieldNumber);
    // Error of this field against each neighbour, both already corrected per phase. The median
    // keeps a scene cut on one side from pulling the field.
    std::vector<double> errors, levels;
    for (qint32 k = -8; k <= 8; k += 2) {
        if (k == 0) continue;
        const qint32 n = fieldNumber + k;
        if (n < 1 || n > fields) continue;
        double level = 0.0;
        const double h = hueChange(grid(video, vp, n), g, &level);
        if (std::isnan(h)) continue;
        errors.push_back(std::remainder(h + base - phaseCorrection(n), 360.0));
        levels.push_back(level);
    }
    if (errors.empty()) return base;
    auto medianOf = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t m = v.size() / 2;
        return v.size() % 2 ? v[m] : (v[m - 1] + v[m]) / 2.0;
    };
    const double own = medianOf(errors);
    // The chroma level pumps from field to field on the same tapes (the burst stays steady): the
    // same median against the neighbours, kept within a factor of 2
    if (gain) *gain = std::clamp(std::exp(-0.8 * medianOf(levels)), 0.5, 2.0);
    // Measured against neighbours that have errors of their own, the estimate overshoots: 0.8 with
    // 8 neighbours left the least flicker on a test tape (pal2d 8.6 -> 3.2, transform3d 4.3 -> 2.6 degrees)
    return base - 0.8 * own;
}

} // namespace ChromaDeflicker
