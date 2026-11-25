#include "CiceDynRestart.h"

#include <algorithm>

#include "atlas/array.h"
#include "atlas/functionspace/NodeColumns.h"
#include "eckit/exception/Exceptions.h"

#include "ijedi/Geometry/Geometry.h"
#include "ijedi/Io/cice/IoCICE.h"

#include "CiceRestartWriter.h"

namespace icemodel {

namespace {
const std::vector<std::string> kCategory = {"iage", "alvl", "vlvl", "dhs", "ffrac"};
const std::vector<std::string> k2D = {"uvel", "vvel", "iceumask", "scale_factor", "coszen",
                                      "swvdr", "swvdf", "swidr", "swidf", "strocnxT",
                                      "strocnyT", "fsnow"};
// stressp_1..4 <-> level 0..3 of stressp
bool stressName(const std::string & name, std::string & field, int & corner) {
  for (const std::string f : {"stressp", "stressm", "stress12"}) {
    if (name.size() == f.size() + 2 && name.compare(0, f.size(), f) == 0
        && name[f.size()] == '_') {
      field = f;
      corner = name[f.size() + 1] - '1';
      return corner >= 0 && corner < 4;
    }
  }
  return false;
}

// The variables are not i-JEDI field metadata names, which IoBase refuses in "field io names":
// the io is built without them and IoCICE::read/write get the names directly.
std::unique_ptr<ijedi::IoCICE> makeIo(const ijedi::Geometry & geom,
                                      const eckit::LocalConfiguration & io) {
  eckit::LocalConfiguration conf;
  conf.set("filetype", "cice");
  conf.set("datapath", io.getString("datapath", "."));
  conf.set("restart_file", io.getString("restart_file"));
  ijedi::IoCICEParameters params;
  params.deserialize(conf);
  return std::make_unique<ijedi::IoCICE>(geom, params);
}
}  // namespace

const std::vector<std::string> & CiceDynRestart::allVariables() {
  static const std::vector<std::string> all = [] {
    std::vector<std::string> v = k2D;
    for (const std::string f : {"stressp", "stressm", "stress12"}) {
      for (int c = 1; c <= 4; ++c) v.push_back(f + "_" + std::to_string(c));
    }
    v.insert(v.end(), kCategory.begin(), kCategory.end());
    return v;
  }();
  return all;
}

CiceDynRestart::CiceDynRestart(const ijedi::Geometry & geom,
                               const eckit::LocalConfiguration & io,
                               const std::vector<std::string> & variables)
    : geom_(geom), io_(io), variables_(variables.empty() ? allVariables() : variables) {
  for (const auto & v : variables_) {
    if (std::find(allVariables().begin(), allVariables().end(), v) == allVariables().end()) {
      throw eckit::UserError("CiceDynRestart: unknown variable " + v, Here());
    }
  }
}

void CiceDynRestart::makeFields(const IceState & state, atlas::FieldSet & fs,
                                eckit::LocalConfiguration & names) const {
  const atlas::functionspace::NodeColumns nodes(geom_.functionSpace());
  for (const auto & v : variables_) {
    const bool cat = std::find(kCategory.begin(), kCategory.end(), v) != kCategory.end();
    const int levels = cat ? state.dims().ncat : 1;
    atlas::Field f = nodes.createField<double>(atlas::option::name(v) | atlas::option::levels(levels));
    atlas::array::make_view<double, 2>(f).assign(0.0);
    fs.add(f);
    names.set(v, v);
  }
}

void CiceDynRestart::read(IceState & state) const {
  atlas::FieldSet fs;
  eckit::LocalConfiguration names;
  makeFields(state, fs, names);
  makeIo(geom_, io_)->read(fs, names, eckit::LocalConfiguration());
  for (const auto & v : variables_) {
    const auto src = atlas::array::make_view<const double, 2>(fs.field(v));
    std::string field;
    int corner = 0;
    if (stressName(v, field, corner)) {
      auto dst = atlas::array::make_view<double, 2>(state.field(field));
      for (idx_t n = 0; n < dst.shape(0); ++n) dst(n, corner) = src(n, 0);
    } else {
      auto dst = atlas::array::make_view<double, 2>(state.field(v));
      for (idx_t n = 0; n < dst.shape(0); ++n) {
        for (idx_t l = 0; l < dst.shape(1); ++l) dst(n, l) = src(n, l);
      }
    }
  }
  // velocity only where the U point is ocean (CICE's umask)
  const IceMesh & mesh = state.mesh();
  auto u = atlas::array::make_view<double, 2>(state.field("uvel"));
  auto w = atlas::array::make_view<double, 2>(state.field("vvel"));
  auto m = atlas::array::make_view<double, 2>(state.field("iceumask"));
  for (idx_t n = 0; n < mesh.nNodes(); ++n) {
    if (mesh.umask(n) < 0.5) {
      u(n, 0) = 0.0;
      w(n, 0) = 0.0;
      m(n, 0) = 0.0;
    }
  }
  state.haloExchange();
}

void CiceDynRestart::write(IceState & state) const {
  state.fillFoldTwins();
  atlas::FieldSet fs;
  eckit::LocalConfiguration names;
  makeFields(state, fs, names);
  for (const auto & v : variables_) {
    auto dst = atlas::array::make_view<double, 2>(fs.field(v));
    std::string field;
    int corner = 0;
    if (stressName(v, field, corner)) {
      const auto src = atlas::array::make_view<const double, 2>(state.field(field));
      for (idx_t n = 0; n < dst.shape(0); ++n) dst(n, 0) = src(n, corner);
    } else {
      const auto src = atlas::array::make_view<const double, 2>(state.field(v));
      for (idx_t n = 0; n < dst.shape(0); ++n) {
        for (idx_t l = 0; l < dst.shape(1); ++l) dst(n, l) = src(n, l);
      }
    }
  }
  // IoCICE::write fails in this i-JEDI build (docs/ijedi-wishlist.md): own block writer
  CiceRestartWriter writer(geom_, io_.getString("datapath", ".") + "/"
                                  + io_.getString("restart_file"));
  for (const auto & v : variables_) {
    const atlas::Field & f = fs.field(v);
    CiceRestartWriter::Target t;
    if (f.shape(1) == 1) {
      t.emplace_back(v, -1);
    } else {
      for (int k = 0; k < f.shape(1); ++k) t.emplace_back(v, k);
    }
    writer.add(f, t);
  }
  writer.write();
}

}  // namespace icemodel
