#include "CiceRestartWriter.h"

#include <netcdf.h>

#include <algorithm>
#include <map>
#include <vector>

#include "atlas/array.h"
#include "atlas/functionspace/NodeColumns.h"
#include "eckit/exception/Exceptions.h"

#include "ijedi/Geometry/Geometry.h"
#include "ijedi/Geometry/mom6/GeometryMOM6.h"

#include "IceMeshFromGeometry.h"

namespace icemodel {

namespace {
void nc(int status, const std::string & what) {
  if (status != NC_NOERR) {
    throw eckit::UserError("CiceRestartWriter: " + what + ": " + nc_strerror(status), Here());
  }
}

// start/count of a block of variable varid: (ncat, nj, ni) at category cat, or (nj, ni);
// a leading time dimension of length 1 is allowed
void blockSlab(int ncid, int varid, const std::string & name, int cat, int i0, int j0, int ni,
               int nj, std::vector<size_t> & start, std::vector<size_t> & count) {
  int ndims = 0;
  nc(nc_inq_varndims(ncid, varid, &ndims), name);
  start.assign(ndims, 0);
  count.assign(ndims, 1);
  if (ndims < 2) throw eckit::UserError("CiceRestartWriter: " + name + " is not 2-D", Here());
  start[ndims - 2] = j0;
  start[ndims - 1] = i0;
  count[ndims - 2] = nj;
  count[ndims - 1] = ni;
  if (cat >= 0) {
    if (ndims < 3) {
      throw eckit::UserError("CiceRestartWriter: " + name + " has no category dimension", Here());
    }
    start[ndims - 3] = cat;
  }
}
}  // namespace

CiceRestartWriter::CiceRestartWriter(const ijedi::Geometry & geom, const std::string & path)
    : geom_(geom), path_(path) {}

void CiceRestartWriter::add(const atlas::Field & field, const Target & target) {
  if (static_cast<int>(target.size()) != field.shape(1)) {
    throw eckit::UserError("CiceRestartWriter: " + field.name() + " has "
                           + std::to_string(field.shape(1)) + " levels, "
                           + std::to_string(target.size()) + " targets", Here());
  }
  items_.emplace_back(field, target);
}

void CiceRestartWriter::write() const {
  const ijedi::GeometryMOM6 & mom6 = mom6Geometry(geom_);
  const auto block = mom6.mom6Block();
  const atlas::functionspace::NodeColumns mfs(mom6.mom6FunctionSpace());
  const size_t bsize = block.size();

  // 1. this task's block of every target, read from the file
  std::vector<std::vector<double>> buffers;
  std::vector<std::pair<std::string, int>> targets;
  {
    int ncid;
    nc(nc_open(path_.c_str(), NC_NOWRITE, &ncid), "open " + path_);
    for (const auto & item : items_) {
      const atlas::Field & jf = item.first;
      const int nlev = jf.shape(1);
      atlas::Field mf = mfs.createField<double>(atlas::option::name(jf.name())
                                                | atlas::option::levels(nlev));
      auto mv = atlas::array::make_view<double, 2>(mf);
      std::vector<double> buf(bsize);
      for (int l = 0; l < nlev; ++l) {
        const auto & t = item.second[l];
        int varid;
        nc(nc_inq_varid(ncid, t.first.c_str(), &varid), "variable " + t.first);
        std::vector<size_t> start, count;
        blockSlab(ncid, varid, t.first, t.second, block.i0, block.j0, block.ni, block.nj, start,
                  count);
        if (bsize > 0) nc(nc_get_vara_double(ncid, varid, start.data(), count.data(), buf.data()),
                          "read " + t.first);
        for (size_t k = 0; k < bsize; ++k) mv(k, l) = buf[k];
      }
      // 2. the JEDI nodes' values into the block (exchange plan of the geometry)
      mom6.gatherFromJedi(jf, &mf);
      for (int l = 0; l < nlev; ++l) {
        std::vector<double> out(bsize);
        for (size_t k = 0; k < bsize; ++k) out[k] = mv(k, l);
        buffers.push_back(std::move(out));
        targets.push_back(item.second[l]);
      }
    }
    nc(nc_close(ncid), "close " + path_);
  }

  // 3. task 0 writes every task's blocks, in one open of the file (serial NetCDF: classic,
  // 64-bit offset and NetCDF-4 restarts alike; one open per task costs minutes on a 2-GB
  // restart with ~200 tasks), once every task has closed the file it read (HDF5 file locking
  // refuses to open a file for writing that another process has open)
  const eckit::mpi::Comm & comm = geom_.getComm();
  comm.barrier();
  const int tagBlock = 9101, tagData = 9102;
  const size_t nt = targets.size();
  if (comm.rank() == 0) {
    int ncid;
    nc(nc_open(path_.c_str(), NC_WRITE, &ncid), "open for writing " + path_);
    std::vector<int> varids(nt);
    for (size_t k = 0; k < nt; ++k) {
      nc(nc_inq_varid(ncid, targets[k].first.c_str(), &varids[k]), targets[k].first);
    }
    std::vector<double> data;
    for (size_t r = 0; r < comm.size(); ++r) {
      int b[4] = {block.i0, block.j0, block.ni, block.nj};
      if (r > 0) comm.receive(b, 4, static_cast<int>(r), tagBlock);
      const size_t n = static_cast<size_t>(b[2]) * b[3];
      if (n == 0) continue;
      if (r > 0) {
        data.resize(nt * n);
        comm.receive(data.data(), nt * n, static_cast<int>(r), tagData);
      }
      for (size_t k = 0; k < nt; ++k) {
        std::vector<size_t> start, count;
        blockSlab(ncid, varids[k], targets[k].first, targets[k].second, b[0], b[1], b[2], b[3],
                  start, count);
        const double * src = r == 0 ? buffers[k].data() : data.data() + k * n;
        nc(nc_put_vara_double(ncid, varids[k], start.data(), count.data(), src),
           "write " + targets[k].first);
      }
    }
    nc(nc_close(ncid), "close " + path_);
  } else {
    const int b[4] = {block.i0, block.j0, block.ni, block.nj};
    comm.send(b, 4, 0, tagBlock);
    if (bsize > 0) {
      std::vector<double> data(nt * bsize);
      for (size_t k = 0; k < nt; ++k) std::copy(buffers[k].begin(), buffers[k].end(),
                                                data.begin() + k * bsize);
      comm.send(data.data(), nt * bsize, 0, tagData);
    }
  }
  comm.barrier();  // the file is complete when write() returns
}

}  // namespace icemodel
