#!/usr/bin/env python
# -*- coding: utf-8 -*

"""
properties module: atom- and orbital-wise (prop_tot) and atom-and-atom-pair-wise
(aap_prop_tot) decompositions, and their redistribution over bonds
(a2ap_redistribute)
"""

import copy
import numpy as np
from pyscf import gto, scf, dft, lo
from pyscf.pbc import dft as pbc_dft
from pyscf.pbc import gto as pbc_gto
from pyscf.pbc import scf as pbc_scf
from typing import Union, Optional

from .pbctools import ewald_e_nuc
from .tools import dim, make_rdm1, orbsym
from .decomp import CompKeys, PROP_KEYS
from .prop_tools import (
    _h_core,
    _e_nuc_pairs,
    _v_nuc_atoms,
    _dip_nuc,
    _vk_dft,
    _xc_energies,
    _orb_atom_occ,
    _solvent,
    _mo_diag,
    _tr_atom,
    _e_jk_atoms,
    _e_dft_x,
)

# IAO orthogonality switch
# can be set via decodense.properties.ORTH_IAO
ORTH_IAO = False

def prop_tot(
    mol: Union[gto.Mole, pbc_gto.Cell],
    mf: Union[
        scf.hf.SCF,
        dft.rks.KohnShamDFT,
        pbc_scf.hf.RHF,
        pbc_scf.uhf.UHF,
        pbc_dft.rks.RKS,
        pbc_dft.uks.UKS,
    ],
    mo_coeff: tuple[np.ndarray, np.ndarray],
    mo_occ: tuple[np.ndarray, np.ndarray],
    rdm1: Optional[np.ndarray],
    minao: str,
    pop_method: str,
    prop_type: str,
    part_method: Optional[str],
    ndo: bool,
    gauge_origin: np.ndarray,
    weights: Optional[list[np.ndarray]],
    atom_ref: Optional[np.ndarray] = None,
) -> dict[str, Union[np.ndarray, list[np.ndarray]]]:
    """
    this function returns atom-decomposed and orbital-decomposed mean-field properties
    """
    # declare nested kernel functions in global scope
    global prop_atom_mo
    global prop_atom_ao
    global prop_orb

    # restricted reference
    if mo_occ[0].size == mo_occ[1].size:
        restrict = np.allclose(mo_coeff[0], mo_coeff[1]) and np.allclose(
            mo_occ[0], mo_occ[1]
        )
    else:
        restrict = False

    # dft logical
    dft_calc = isinstance(mf, dft.rks.KohnShamDFT)

    # ndo assertion
    if dft_calc and ndo:
        raise NotImplementedError(
            "NDOs for KS-DFT do not yield a lossless decomposition"
        )

    # ao dipole integrals with specified gauge origin
    if prop_type == "dipole":
        with mol.with_common_origin(gauge_origin):
            ao_dip = mol.intor_symmetric("int1e_r", comp=3)
    else:
        ao_dip = None

    # compute total 1-RDMs (AO basis), identical for both spins if restricted
    rdm1_tot_a = make_rdm1(mo_coeff[0], mo_occ[0])
    rdm1_tot = np.array(
        [rdm1_tot_a, rdm1_tot_a if restrict else make_rdm1(mo_coeff[1], mo_occ[1])]
    )
    rdm1_from_mos = rdm1 is None
    if rdm1 is None:
        rdm1 = rdm1_tot
    if rdm1.ndim == 2:
        rdm1 = np.array([rdm1, rdm1]) * 0.5
    del rdm1_tot_a

    # mol object projected into minao basis
    if pop_method == "iao":
        pmol = lo.iao.reference_mol(mol, minao=minao)
    else:
        pmol = mol

    # molecular dimensions
    alpha, beta = dim(mo_occ)
    natm = pmol.natm

    # nuclear repulsion property
    if prop_type == "energy":
        if isinstance(mol, pbc_gto.Cell):
            prop_nuc_rep = ewald_e_nuc(mol)
        else:
            prop_nuc_rep = 0.5 * np.sum(_e_nuc_pairs(pmol), axis=1)
    elif prop_type == "dipole":
        prop_nuc_rep = _dip_nuc(pmol, gauge_origin)

    # spin-summed total 1-RDM
    rdm1_tot_sum = np.sum(rdm1_tot, axis=0)

    # core hamiltonian, solvent contributions and fock potential
    # (only needed for energies)
    kin = nuc = e_nuc_att = vj = vk = None
    pot_solv = nuc_solv = vdW_solv = None
    if prop_type == "energy":
        # spin-summed 1-RDM and the 1-RDM(s) passed to the j/k builds
        rdm1_sum = np.sum(rdm1, axis=0)
        rdm1_jk = rdm1_sum if restrict else rdm1
        # core hamiltonian (incl. tr(V_K D) of the individual atomic potentials)
        kin, nuc, e_nuc_att = _h_core(mol, mf, rdm1_tot_sum)
        # get possible solvent contributions
        pot_solv, nuc_solv, vdW_solv = _solvent(mol, mf, rdm1_sum)
        # (unscaled) exact exchange is needed for hf and hybrid dft (same threshold as in _vk_dft())
        if dft_calc:
            with_k = abs(mf._numint.rsh_and_hybrid_coeff(mf.xc)[2]) > 1e-10
        else:
            with_k = True
        # fock potential (coulomb and exact exchange from a single call)
        if hasattr(mf, "vj"):
            vj = mf.vj
            if hasattr(mf, "vk"):
                vk = copy.copy(mf.vk)
            elif with_k:
                _, vk = mf.get_jk(mol=mol, dm=rdm1_jk, with_j=False, with_k=True)
        else:
            vj, vk = mf.get_jk(mol=mol, dm=rdm1_jk, with_k=with_k)

    # (i)ao-to-atom indices for the ao-based (eda) partitioning;
    # pop_method == "iao": orthonormal iaos per spin
    # (lossless, since the occupied space lies within the iao span)
    # note: iaos are NOT orthogonalized here
    iao_c = sc = iao_xc = None
    if part_method == "ao":
        if pop_method == "iao":
            if isinstance(mol, pbc_gto.Cell):
                raise NotImplementedError("IAO-based EDA is not implemented for PBC")
            if ndo or not rdm1_from_mos:
                raise NotImplementedError(
                    "IAO-based EDA requires a 1-RDM built from the (non-NDO) MOs"
                )
            s = mol.intor_symmetric("int1e_ovlp")
            iao_c = []
            for i, spin_mo in enumerate((alpha, beta)):
                if i == 1 and (restrict or spin_mo.size == 0):
                    iao_c.append(iao_c[0])  # identical iaos / no beta electrons
                    continue
                c_iao = lo.iao.iao(mol, mo_coeff[i][:, spin_mo], minao=minao)
                iao_c.append(lo.vec_lowdin(c_iao, s) if ORTH_IAO else c_iao)
            # dual coefficients S C (C^T S C)^-1, so that sc^T D sc is the iao-basis
            # 1-RDM (= S C for orthonormal iaos)
            sc = [np.linalg.solve(c.T @ s @ c, c.T @ s).T for c in iao_c]
            ao_atm = np.array([lbl[0] for lbl in pmol.ao_labels(fmt=None)])
            if dft_calc:
                # iaos, iao-basis 1-RDMs and iao-to-atom indices for the xc partitioning
                if restrict:
                    iao_xc = ([iao_c[0]], [sc[0].T @ rdm1_tot_sum @ sc[0]], ao_atm)
                else:
                    iao_xc = (iao_c, [sc[i].T @ rdm1_tot[i] @ sc[i] for i in range(2)], ao_atm)
        else:
            ao_atm = np.array([lbl[0] for lbl in mol.ao_labels(fmt=None)])

    # xc energy contributions: atom-wise ("mo"/"ao") or orbital-wise
    e_xc: Optional[Union[np.ndarray, list[np.ndarray]]] = None
    e_xc_nlc: Optional[Union[np.ndarray, list[np.ndarray]]] = None

    if dft_calc:
        if prop_type == "energy":
            # update exchange operator wrt range-separated parameter and exact exchange components
            vk = _vk_dft(mol, mf, mf.xc, rdm1_jk, vk)
            # xc energy (incl. nlc (vv10)) from individual atoms or orbitals
            e_xc, e_xc_nlc = _xc_energies(
                mol, mf, mo_coeff, mo_occ, rdm1, weights, part_method, natm, iao=iao_xc
            )

    if prop_type == "energy":
        # spin-summed coulomb potential
        if not restrict:
            vj_sum = np.sum(vj, axis=0)
        # global nuclear attraction: 1/2 tr(V_K D) for all atoms K
        e_nuc_att_glob = 0.5 * e_nuc_att

    def finalize_atom_e(res: dict[str, np.ndarray]) -> None:
        """
        this function adds the atom-wise energy terms that are computed outside the
        kernels (solvent nuclear and vdw terms, xc and nlc energies), and the sum of
        all electronic contributions
        """
        if nuc_solv is not None:
            res[CompKeys.solvent] += nuc_solv
        if vdW_solv is not None:
            res[CompKeys.solvent_vdw] = np.asarray(vdW_solv, dtype=np.float64)
        # additional xc energy contribution
        if e_xc is not None:
            res[CompKeys.xc] = e_xc
        if e_xc_nlc is not None:
            res[CompKeys.xc_nlc] = e_xc_nlc
        # sum up electronic contributions
        res[CompKeys.el] = sum(res.values())

    def prop_atom_mo() -> dict[str, np.ndarray]:
        """
        this function adds the atom-wise energy terms that are computed outside the
        kernels (solvent nuclear and vdw terms, xc and nlc energies), and the sum of
        all electronic contributions
        """
        # orbital-to-atom occupation factors and occupied mo coefficients
        F = _orb_atom_occ(mo_occ, weights, (alpha, beta), natm)
        c = [mo_coeff[i][:, spin_mo] for i, spin_mo in enumerate((alpha, beta))]

        def tr_atom(op: np.ndarray, spin: Optional[int] = None) -> np.ndarray:
            """
            this function returns tr(op d_K) for all atoms K,
            for one spin or summed over spins
            """
            return _tr_atom(op, c, F, restrict, spin)

        # init results
        res: dict[str, np.ndarray] = {}
        if prop_type == "energy":
            if restrict:
                res[CompKeys.coul] = 0.5 * tr_atom(vj)
                res[CompKeys.exch] = -0.25 * tr_atom(vk)
            else:
                res[CompKeys.coul] = 0.5 * tr_atom(vj_sum)
                res[CompKeys.exch] = -0.5 * (tr_atom(vk[0], 0) + tr_atom(vk[1], 1))
            res[CompKeys.kin] = tr_atom(kin)
            res[CompKeys.nuc_att_loc] = 0.5 * tr_atom(nuc)
            res[CompKeys.nuc_att_glob] = e_nuc_att_glob
            if pot_solv is not None:
                res[CompKeys.solvent] = tr_atom(pot_solv)
            finalize_atom_e(res)
        elif prop_type == "dipole":
            res[CompKeys.el] = -tr_atom(ao_dip).T
        return res

    def prop_atom_ao() -> dict[str, np.ndarray]:
        """
        this function returns AO-based atom-wise (EDA - energy density analysis)
        energy/dipole contributions of all atoms, using
        sum_{mu in K} sum_nu O_munu D_munu
        in the ao basis, or (pop_method == "iao") in the orthonormal iao basis
        """

        def _per_atom(op: np.ndarray, dm: np.ndarray) -> np.ndarray:
            # per-(i)ao contributions sum_nu op_munu dm_munu, summed per atom
            o = np.einsum("...ij,ij->...i", op, dm)
            if o.ndim == 1:
                return np.bincount(ao_atm, weights=o, minlength=natm)
            return np.stack([np.bincount(ao_atm, weights=x, minlength=natm) for x in o])

        def tr_atom(op: np.ndarray, spin: Optional[int] = None) -> np.ndarray:
            # spin None: spin-summed 1-RDM; spin 0/1: 1-RDM of that spin
            if iao_c is None:
                return _per_atom(op, rdm1_tot_sum if spin is None else rdm1_tot[spin])
            if spin is not None:
                return _per_atom(
                    iao_c[spin].T @ op @ iao_c[spin],
                    sc[spin].T @ rdm1_tot[spin] @ sc[spin],
                )
            if restrict:
                return _per_atom(iao_c[0].T @ op @ iao_c[0], sc[0].T @ rdm1_tot_sum @ sc[0])
            return tr_atom(op, 0) + tr_atom(op, 1)

        # init results
        res: dict[str, np.ndarray] = {}
        if prop_type == "energy":
            if restrict:
                res[CompKeys.coul] = 0.5 * tr_atom(vj)
                res[CompKeys.exch] = -0.25 * tr_atom(vk)
            else:
                res[CompKeys.coul] = 0.5 * tr_atom(vj_sum)
                res[CompKeys.exch] = -0.5 * (tr_atom(vk[0], 0) + tr_atom(vk[1], 1))
            res[CompKeys.kin] = tr_atom(kin)
            res[CompKeys.nuc_att_loc] = 0.5 * tr_atom(nuc)
            res[CompKeys.nuc_att_glob] = e_nuc_att_glob
            if pot_solv is not None:
                res[CompKeys.solvent] = tr_atom(pot_solv)
            finalize_atom_e(res)
        elif prop_type == "dipole":
            res[CompKeys.el] = -tr_atom(ao_dip).T
        return res

    def prop_orb() -> dict[str, list[np.ndarray]]:
        """
        this function returns orbital-wise energy/dipole contributions of all occupied
        spin-orbitals
        """
        # occupied mo coefficients and occupations
        # ordered by position within the spin channel
        c = [mo_coeff[i][:, spin_mo] for i, spin_mo in enumerate((alpha, beta))]
        occ = [mo_occ[i][spin_mo] for i, spin_mo in enumerate((alpha, beta))]

        def tr_orb(op: np.ndarray, per_spin: bool = False) -> list[np.ndarray]:
            """
            this function returns tr(op d_m) for all occupied spin-orbitals m, per spin
            (op[i] is the operator of spin i)
            """
            if restrict and not per_spin:
                o = occ[0] * _mo_diag(op, c[0])
                return [o, o.copy()]
            return [
                occ[i] * _mo_diag(op[i] if per_spin else op, c[i]) for i in range(2)
            ]

        # init results
        res: dict[str, list[np.ndarray]] = {}
        if prop_type == "energy":
            if restrict:
                res[CompKeys.coul] = [0.5 * x for x in tr_orb(vj)]
                res[CompKeys.exch] = [-0.25 * x for x in tr_orb(vk)]
            else:
                res[CompKeys.coul] = [0.5 * x for x in tr_orb(vj_sum)]
                res[CompKeys.exch] = [-0.5 * x for x in tr_orb(vk, per_spin=True)]
            res[CompKeys.kin] = tr_orb(kin)
            res[CompKeys.nuc_att] = tr_orb(nuc)
            if pot_solv is not None:
                res[CompKeys.solvent] = tr_orb(pot_solv)
            # additional xc energy contribution (e_xc is indexed by mo index)
            if e_xc is not None:
                res[CompKeys.xc] = [
                    e_xc[i][spin_mo] for i, spin_mo in enumerate((alpha, beta))
                ]
            if e_xc_nlc is not None:
                res[CompKeys.xc_nlc] = [
                    e_xc_nlc[i][spin_mo] for i, spin_mo in enumerate((alpha, beta))
                ]
            # sum up electronic contributions
            res[CompKeys.el] = [sum(v[i] for v in res.values()) for i in range(2)]
        elif prop_type == "dipole":
            res[CompKeys.el] = [-x.T for x in tr_orb(ao_dip)]
        return res

    # perform decomposition
    prop: dict[str, Union[np.ndarray, list[np.ndarray]]]
    if part_method in ["mo", "ao"]:
        # execute kernel (all atoms at once)
        prop = prop_atom_mo() if part_method == "mo" else prop_atom_ao()
        if ndo:
            prop[CompKeys.struct] = np.zeros_like(prop_nuc_rep)
        else:
            prop[CompKeys.struct] = prop_nuc_rep
        prop[CompKeys.tot] = prop[CompKeys.el] + prop[CompKeys.struct]

        if (prop_type == "energy") and (atom_ref is not None):
            prop[CompKeys.atom_ref] = atom_ref
            prop[CompKeys.tot_rel] = prop[CompKeys.tot] - atom_ref

        return {**prop}
    else:  # orbs
        # execute kernel (all occupied spin-orbitals at once)
        prop = prop_orb()
        if ndo:
            prop[CompKeys.struct] = np.zeros_like(prop_nuc_rep)
        else:
            prop[CompKeys.struct] = prop_nuc_rep
        prop[CompKeys.tot] = prop[CompKeys.el]
        return {
            **prop,
            CompKeys.mo_occ: [mo_occ[0][alpha], mo_occ[1][beta]],
            CompKeys.orbsym: orbsym(mol, (mo_coeff[0][:, alpha], mo_coeff[1][:, beta])),
        }


def aap_prop_tot(
    mol: gto.Mole,
    mf: Union[
        scf.hf.SCF,
        dft.rks.KohnShamDFT,
        pbc_scf.hf.RHF,
        pbc_scf.uhf.UHF,
        pbc_dft.rks.RKS,
        pbc_dft.uks.UKS,
    ],
    mo_coeff: tuple[np.ndarray, np.ndarray],
    mo_occ: tuple[np.ndarray, np.ndarray],
    rdm1: Optional[np.ndarray],
    minao: str,
    pop_method: str,
    weights: list[np.ndarray],
) -> dict[str, Union[np.ndarray, list[np.ndarray]]]:
    """
    this function returns atom-and-atom-pair-decomposed mean-field properties
    """

    # restricted reference
    if mo_occ[0].size == mo_occ[1].size:
        restrict = np.allclose(mo_coeff[0], mo_coeff[1]) and np.allclose(
            mo_occ[0], mo_occ[1]
        )
    else:
        restrict = False

    # dft logical
    dft_calc = isinstance(mf, dft.rks.KohnShamDFT)

    # compute total 1-RDMs (AO basis), identical for both spins if restricted
    rdm1_from_mos = rdm1 is None
    if rdm1 is None:
        rdm1_a = make_rdm1(mo_coeff[0], mo_occ[0])
        rdm1 = np.array(
            [rdm1_a, rdm1_a if restrict else make_rdm1(mo_coeff[1], mo_occ[1])]
        )
        del rdm1_a
    if rdm1.ndim == 2:
        rdm1 = np.array([rdm1, rdm1]) * 0.5

    # mol object projected into minao basis
    if pop_method == "iao":
        pmol = lo.iao.reference_mol(mol, minao=minao)
    else:
        pmol = mol

    # molecular dimensions
    natm = pmol.natm
    npairs = natm * (natm - 1) // 2
    iu0, iu1 = np.triu_indices(natm, k=1)

    # nuclear repulsion property
    prop_nuc_rep = _e_nuc_pairs(pmol)[iu0, iu1]

    # orbital-to-atom occupation factors and occupied mo coefficients
    spin_mos = dim(mo_occ)
    F = _orb_atom_occ(mo_occ, weights, spin_mos, natm)
    c = [mo_coeff[i][:, spin_mo] for i, spin_mo in enumerate(spin_mos)]

    # no solvent contributions (yet) -> NYI

    # atom-wise kinetic energies and atom-atom energy matrices
    e_kin = _tr_atom(mol.intor_symmetric("int1e_kin"), c, F, restrict)
    nuc_att = np.array([_tr_atom(v, c, F, restrict) for v in _v_nuc_atoms(mol)])
    coul, exch = _e_jk_atoms(mol, mf, c, F, restrict)

    # xc energies of individual atoms
    if dft_calc:
        # "pure" xc energy and its nlc part (vv10)
        e_xc, e_xc_nlc = _xc_energies(
            mol, mf, mo_coeff, mo_occ, rdm1, weights, "mo", natm
        )
        if e_xc_nlc is None:
            e_xc_nlc = np.zeros(natm, dtype=np.float64)
        # exact exchange included in the DFT XC energy
        e_dft_x = _e_dft_x(mol, mf, rdm1, c, F, exch, restrict, rdm1_from_mos)
    # end if dft_calc

    # atom (diagonal) and atom-pair (off-diagonal) contributions
    zeros_ap = np.zeros(npairs, dtype=np.float64)

    def _a_ap(mat: np.ndarray) -> np.ndarray:
        """
        this function takes an atom-atom energy matrix mat (mat[K,L]: interaction
        of the electron cloud of atom K, or for nuc_att its nucleus, with the electron
        cloud of atom L) and returns the atom contributions mat[K,K] followed by the
        atom-pair contributions mat[K,L] + mat[L,K] (K < L)
        """
        return np.concatenate((np.diag(mat), mat[iu0, iu1] + mat[iu1, iu0]))

    prop: dict[str, Union[np.ndarray, list[np.ndarray]]] = {
        CompKeys.coul: _a_ap(coul),
        CompKeys.exch: _a_ap(exch),
        CompKeys.kin: np.concatenate((e_kin, zeros_ap)),
        CompKeys.nuc_att: _a_ap(nuc_att),
    }

    if dft_calc:
        prop[CompKeys.exch_DFT] = np.concatenate((e_dft_x, zeros_ap))
        prop[CompKeys.xc] = np.concatenate((e_xc, zeros_ap))
        prop[CompKeys.xc_nlc] = np.concatenate((e_xc_nlc, zeros_ap))

    # sum up electronic contributions
    prop[CompKeys.el] = sum(prop.values())

    if dft_calc:
        ex = prop.pop(CompKeys.exch)
        # atom contributions to the (full) exact exchange energy
        at_contribs = ex[:natm] + 0.5 * (
            np.bincount(iu0, weights=ex[natm:], minlength=natm)
            + np.bincount(iu1, weights=ex[natm:], minlength=natm)
        )
        # fractions (guard against atoms without any exchange contribution)
        e_xc_atom = (
            prop.pop(CompKeys.xc)
            + prop.pop(CompKeys.exch_DFT)
            + prop.pop(CompKeys.xc_nlc)
        )[:natm]
        fracs = np.divide(
            e_xc_atom,
            at_contribs,
            out=np.zeros(natm, dtype=np.float64),
            where=np.abs(at_contribs) > 1.0e-14,
        )
        # scaled quantities
        prop[CompKeys.xc] = np.concatenate(
            (fracs * ex[:natm], 0.5 * (fracs[iu0] + fracs[iu1]) * ex[natm:])
        )
        # re-sum electronic contributions
        del prop[CompKeys.el]
        prop[CompKeys.el] = sum(prop.values())
    # end if dft_calc

    prop[CompKeys.struct] = np.concatenate(
        (np.zeros(natm, dtype=np.float64), prop_nuc_rep)
    )
    prop[CompKeys.tot] = prop[CompKeys.el] + prop[CompKeys.struct]

    return {**prop}


# end aap_prop_tot


def a2ap_redistribute(
    res: dict[str, np.ndarray],
    a2ap_weights: np.ndarray,
    bond_mask: Optional[np.ndarray] = None,
    atom_ref: Optional[np.ndarray] = None,
    aap: bool = False,
) -> dict[str, np.ndarray]:
    """
    this function redistributes atom-wise (aap = False) or
    atom-and-atom-pair-wise (aap = True) energies over the bonds:
    1. (aap only) the energy of each atom pair that is not a bond
       is split equally over its two atoms
    2. the atom energies are redistributed over the bonds using a2ap_weights,
       and (aap only) the energies of the bonded atom pairs are added
    3. (if atom_ref is given) the isolated-atom energies are redistributed in the
       same way and subtracted from the total energy, saved under CompKeys.tot_rel
    only the keys in PROP_KEYS (see decomp.py) are redistributed, all other keys are discarded.
    returns:
    - the bond-wise results
    note: assumes that the rows of a2ap_weights are normalized, in order to achieve a
    lossless decomposition (atoms without bonds have zero weights, see bond_mbo)
    """
    natm, npairs = a2ap_weights.shape
    if bond_mask is None:
        bond_mask = np.ones(npairs, dtype=bool) # treat every atom pair as a bond
    nb = ~bond_mask

    # weights from atoms to bonds only
    a2b_weights = a2ap_weights[:, bond_mask]

    # atom and bond indices
    iu0, iu1 = np.triu_indices(natm, k=1)

    bond_res: dict[str, np.ndarray] = {}

    for k, v in res.items():
        if k not in PROP_KEYS:
            continue
        v = np.asarray(v, dtype=np.float64)
        if aap:
            if v.shape != (natm + npairs,):
                raise ValueError(
                    f"{k}: expected atom-and-atom-pair-wise array of shape "
                    f"({natm + npairs},), got {v.shape}"
                )
            e_atom, e_pair = v[:natm].copy(), v[natm:]
            # 1. split the energy of non-bonded atom pairs equally over both atoms
            e_atom += 0.5 * (
                np.bincount(iu0[nb], weights=e_pair[nb], minlength=natm)
                + np.bincount(iu1[nb], weights=e_pair[nb], minlength=natm)
            )
            e_bond = e_pair[bond_mask]
        else:
            if v.shape != (natm,):
                raise ValueError(
                    f"{k}: expected atom-wise array of shape ({natm},), got {v.shape}"
                )
            e_atom, e_bond = v, 0.0
        # 2. redistribute atom energies over the bonds
        bond_res[k] = e_atom @ a2b_weights + e_bond

    # 3. total energy relative to the isolated atoms
    if atom_ref is not None:
        bond_res[CompKeys.tot_rel] = bond_res[CompKeys.tot] - atom_ref @ a2b_weights

    # atom indices of the bonds
    bond_res[CompKeys.bonds] = np.column_stack((iu0[bond_mask], iu1[bond_mask]))

    return bond_res


# end def a2ap_redistribute()
