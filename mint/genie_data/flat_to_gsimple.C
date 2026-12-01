// Convert a flat MINT flux file (mint.genie_flux.write_flat) into the
// GSimpleNtpFlux format GENIE reads ("gsimple:" in gevgen_fnal).
//
//   root -l -b -q 'flat_to_gsimple.C("mint_flux.root", "mint_gsimple.root")'
//
// Needs GENIE's flux library and headers: run after sourcing GENIE's setup,
// with $GENIE/lib and log4cpp's lib directory on LD_LIBRARY_PATH, and
// $GENIE/src and log4cpp's include directory on ROOT_INCLUDE_PATH.
// mint.genie_flux.to_gsimple() sets that up and runs this macro.
//
// GENIE's libraries are linked with a flat namespace, so they only load once
// everything they use is already loaded: hence the explicit list, in link
// order, and the conversion code declared only after it.

static const char* kConvert = R"CODE(
#include "Tools/Flux/GSimpleNtpFlux.h"

int mint_flat_to_gsimple(const char* in_path, const char* out_path)
{
  TFile fin(in_path);
  TTree* tin = (TTree*)fin.Get("mint_flux");
  TTree* min = (TTree*)fin.Get("mint_meta");
  if (!tin || !min) {
    Error("flat_to_gsimple", "%s has no mint_flux/mint_meta trees", in_path);
    return 1;
  }

  Double_t wgt, vtxx, vtxy, vtxz, vtxt, dist, px, py, pz, E, protons;
  Int_t pdg;
  tin->SetBranchAddress("wgt", &wgt);
  tin->SetBranchAddress("vtxx", &vtxx);
  tin->SetBranchAddress("vtxy", &vtxy);
  tin->SetBranchAddress("vtxz", &vtxz);
  tin->SetBranchAddress("vtxt", &vtxt);
  tin->SetBranchAddress("dist", &dist);
  tin->SetBranchAddress("px", &px);
  tin->SetBranchAddress("py", &py);
  tin->SetBranchAddress("pz", &pz);
  tin->SetBranchAddress("E", &E);
  tin->SetBranchAddress("pdg", &pdg);
  min->SetBranchAddress("protons", &protons);
  min->GetEntry(0);

  TFile fout(out_path, "RECREATE");
  auto* entry = new genie::flux::GSimpleNtpEntry;
  auto* meta = new genie::flux::GSimpleNtpMeta;
  // the class names must be explicit: the templated Branch() silently makes no
  // branch for GSimpleNtpMeta when run through the interpreter
  TTree* flux = new TTree("flux", "MINT neutrino rays (GSimpleNtpFlux)");
  flux->Branch("entry", "genie::flux::GSimpleNtpEntry", &entry);
  TTree* mtree = new TTree("meta", "MINT flux metadata (GSimpleNtpMeta)");
  mtree->Branch("meta", "genie::flux::GSimpleNtpMeta", &meta);

  const UInt_t metakey = 1;
  Double_t minwgt = 1e300, maxwgt = 0, maxE = 0;
  const Long64_t n = tin->GetEntries();
  for (Long64_t i = 0; i < n; ++i) {
    tin->GetEntry(i);
    entry->Reset();
    entry->wgt = wgt;
    entry->vtxx = vtxx;
    entry->vtxy = vtxy;
    entry->vtxz = vtxz;
    entry->vtxt = vtxt;
    entry->dist = dist;
    entry->px = px;
    entry->py = py;
    entry->pz = pz;
    entry->E = E;
    entry->pdg = pdg;
    entry->metakey = metakey;
    flux->Fill();
    minwgt = std::min(minwgt, wgt);
    maxwgt = std::max(maxwgt, wgt);
    maxE = std::max(maxE, E);
    meta->AddFlavor(pdg);
  }

  meta->maxEnergy = maxE;
  meta->minWgt = minwgt;
  meta->maxWgt = maxwgt;
  meta->protons = protons;   // the weights are per this exposure
  meta->infiles.push_back(in_path);
  meta->seed = 0;
  meta->metakey = metakey;
  mtree->Fill();

  fout.Write();
  printf("flat_to_gsimple: %lld rays, weights %.3e to %.3e, E_max %.1f GeV -> %s\n",
         n, minwgt, maxwgt, maxE, out_path);
  return 0;
}
)CODE";

void flat_to_gsimple(const char* in_path, const char* out_path)
{
  const char* libs[] = {"liblog4cpp", "libGFwMsg", "libGFwReg", "libGFwAlg",
                        "libGFwInt", "libGFwGHEP", "libGFwNum", "libGFwUtl",
                        "libGFwParDat", "libGFwEG", "libGFwNtp", "libGTlGeo",
                        "libGTlFlx"};
  for (const char* lib : libs) {
    if (gSystem->Load(lib) < 0) {
      Error("flat_to_gsimple", "could not load %s", lib);
      gSystem->Exit(1);
    }
  }
  if (!gInterpreter->Declare(kConvert)) gSystem->Exit(1);
  int status = gInterpreter->ProcessLine(
      Form("mint_flat_to_gsimple(\"%s\", \"%s\");", in_path, out_path));
  if (status != 0) gSystem->Exit(1);
}
