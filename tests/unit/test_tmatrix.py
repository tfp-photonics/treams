import copy

import numpy as np

import treams
from treams import TMatrix


def isclose(a, b, rel_tol=1e-09, abs_tol=0.0):
    return abs(a - b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)


class TestInit:
    def test_simple(self):
        tm = TMatrix(np.eye(6), k0=1)
        assert (
            np.all(tm == np.eye(6))
            and tm.k0 == 1
            and tm.material == (1, 1, 0)
            and tm.basis == treams.SphericalWaveBasis.default(1)
            and tm.poltype == treams.config.POLTYPE
        )

    def test_complex(self):
        tm = TMatrix(
            np.diag([1, 2]),
            k0=3,
            material=[2, 8, 1],
            basis=treams.SphericalWaveBasis([[1, 0, 0], [1, 0, 1]], [1, 0, 0]),
        )
        assert (
            np.all(tm == np.diag([1, 2]))
            and tm.k0 == 3
            and tm.material == (2, 8, 1)
            and tm.basis == treams.SphericalWaveBasis([[1, 0, 0], [1, 0, 1]], [1, 0, 0])
        )


class TestSphere:
    def test(self):
        tm = TMatrix.sphere(2, 3, 4, [(2, 1, 1), (9, 1, 2)])
        del tm.modetype
        m = treams.coeffs.mie([1, 2], [12], [2, 9], [1, 1], [1, 2])
        assert (
            np.all(np.diag(tm)[:6:2] == m[0, 1, 1])
            and np.all(np.diag(tm)[1:6:2] == m[0, 0, 0])
            and np.all(np.diag(tm)[6::2] == m[1, 1, 1])
            and np.all(np.diag(tm)[7::2] == m[1, 0, 0])
            and np.all(np.diag(tm, -1)[:6:2] == m[0, 0, 1])
            and np.all(np.diag(tm, 1)[:6:2] == m[0, 1, 0])
            and np.all(np.diag(tm, -1)[6::2] == m[1, 0, 1])
            and np.all(np.diag(tm, 1)[6::2] == m[1, 1, 0])
            and np.all(np.diag(tm, -1)[1:6:2] == 0)
            and np.all(np.diag(tm, 1)[1:6:2] == 0)
            and np.all(np.diag(tm, -1)[7::2] == 0)
            and np.all(np.diag(tm, 1)[7::2] == 0)
            and np.all(np.triu(tm, 2) == 0)
            and np.all(np.tril(tm, -2) == 0)
            and tm.k0 == 3
            and tm.material == (9, 1, 2)
            and tm.poltype == "helicity"
            and tm.basis == treams.SphericalWaveBasis.default(2)
        )


    def test_chiral_parity(self):
        materials = [treams.Material(5, 1, 1), treams.Material()]
        hel = TMatrix.sphere(1, 1, [1], materials, poltype="helicity")
        par = TMatrix.sphere(1, 1, [1], materials, poltype="parity")
        assert np.allclose(np.asarray(par.changepoltype("helicity")), np.asarray(hel))

    def test_dparams_zero(self):
        tm1 = TMatrix.sphere(2, 0.5, [2, 4], [4 + 0.1j, -6 + 1j, 1.5])
        tm2 = TMatrix.sphere(2, 0.5, [2, 4], [4 + 0.1j, -6 + 1j, 1.5], dparams=[(0, 0), (0, 0)])
        assert np.allclose(np.asarray(tm1), np.asarray(tm2))

    def test_dperp(self):
        tm = TMatrix.sphere(2, 0.5, 4, [-6 + 1j, 1.5], poltype="parity", dparams=(0.2 + 0.1j, 0))
        tm1 = -0.551993891690600 + 0.436582385750927j
        te1 = -0.600117766858772 - 0.465492516288371j
        tm2 = -0.838787564404666 - 0.163653357328230j
        te2 = -0.080971722197646 - 0.250402634523214j
        expect = np.diag([tm1, te1] * 3 + [tm2, te2] * 5)
        assert np.allclose(np.asarray(tm), expect, rtol=1e-12, atol=1e-12)

    def test_dpar(self):
        tm = TMatrix.sphere(2, 0.5, 4, [-6 + 1j, 1.5], poltype="parity", dparams=(0, 0.1 - 0.02j))
        tm1 = -0.451016436438867 + 0.445865353959282j
        te1 = -0.638011154595584 - 0.448105833626828j
        tm2 = -0.905328241427257 + 0.067582557811206j
        te2 = -0.096978405842480 - 0.267366088369018j
        expect = np.diag([tm1, te1] * 3 + [tm2, te2] * 5)
        assert np.allclose(np.asarray(tm), expect, rtol=1e-12, atol=1e-12)

class TestProperties:
    def test_xs_ext_avg(self):
        tm = TMatrix.sphere(2, 3, [4], [(2 + 1j, 1, 1), (9, 1, 2)])
        assert isclose(tm.xs_ext_avg, 2.9294930236877077)

    def test_xs_ext_avg_kappa_zero(self):
        tm = TMatrix.sphere(2, 3, [4], [(2 + 1j, 3), (9, 4)])
        assert isclose(tm.xs_ext_avg, 0.15523595021864234)

    def test_xs_sca_avg(self):
        tm = TMatrix.sphere(2, 3, [4], [(2 + 1j, 1, 1), (9, 1, 2)])
        assert isclose(tm.xs_sca_avg, 1.6603264386283758)

    def test_xs_sca_avg_kappa_zero(self):
        tm = TMatrix.sphere(2, 3, [4], [(2 + 1j, 3), (9, 4)])
        assert isclose(tm.xs_sca_avg, 0.08434021223849283)

    def test_cd(self):
        tm = TMatrix.sphere(2, 3, [4], [(2 + 1j, 1, 1), (9, 1, 2)])
        assert isclose(tm.cd, -0.9230263013362784)

    def test_chi(self):
        tm = TMatrix.sphere(2, 3, [4], [(2 + 1j, 1, 1), (9, 1, 2)])
        assert isclose(tm.chi, 0.7483463517622965)

    def test_db(self):
        tm = TMatrix.sphere(2, 3, [4], [(2 + 1j, 1, 1), (9, 1, 2)])
        assert isclose(tm.db, 0.6085814346536764)

    def test_modes(self):
        tm = TMatrix.sphere(2, 3, [4], [(2 + 1j, 1, 1), (9, 1, 2)])
        l, m, pol = tm.basis.lms
        assert (
            np.all(l == 6 * [1] + 10 * [2])
            and np.all(m == [-1, -1, 0, 0, 1, 1, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2])
            and np.all(pol == [int((i + 1) % 2) for i in range(16)])
        )


class TestXs:
    def test(self):
        tm = TMatrix.sphere(2, 3, [4], [(2 + 1j, 1, 1), (9, 1, 2)])
        illu = treams.plane_wave([0, 0, 1], [0.5, 0], k0=tm.k0, material=tm.material)
        xs = tm.xs(illu, 0.125)
        assert isclose(xs[0], 3.194830855171616,) and isclose(xs[1], 5.63547158)


class TestTranslate:
    def test(self):
        tm = TMatrix.sphere(3, 0.1, [0.2], [(2 + 1j, 1.1, 1), (9, 1, 2)])
        m = copy.deepcopy(tm)
        rs = np.array([[0.1, 0.2, 0.3], [-0.4, -0.5, -0.4]])
        tm = tm.translate(rs[0])
        tm = tm.translate(rs[1])
        tm = tm.translate(-rs[0] - rs[1])
        assert np.all(np.abs(tm - m) < 1e-8)

    def test_kappa_zero(self):
        tm = TMatrix.sphere(3, 0.1, [0.2], [(2 + 1j, 1.1), (9, 1)])
        m = copy.deepcopy(tm)
        rs = np.array([[0.1, 0.2, 0.3], [-0.4, -0.5, -0.4]])
        tm.translate(rs[0])
        tm.translate(rs[1])
        tm.translate(-rs[0] - rs[1])
        assert np.all(np.abs(tm - m) < 1e-8)


class TestClusterRotate:
    def test(self):
        tms = [TMatrix.sphere(3, 0.1, [0.1], [i * i, 1]) for i in range(1, 5)]
        rs1 = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0], [0, 0, 0.2]])
        tm1 = TMatrix.cluster(tms, rs1)
        tm1 = tm1.interaction.solve().expand(treams.SphericalWaveBasis.default(3))
        tm1 = tm1.rotate(1, 2, 3)
        a = np.array([[np.cos(1), -np.sin(1), 0], [np.sin(1), np.cos(1), 0], [0, 0, 1]])
        b = np.array([[np.cos(2), 0, np.sin(2)], [0, 1, 0], [-np.sin(2), 0, np.cos(2)]])
        c = np.array([[np.cos(3), -np.sin(3), 0], [np.sin(3), np.cos(3), 0], [0, 0, 1]])
        rs2 = (a @ b @ c @ rs1.T).T
        tm2 = TMatrix.cluster(tms, rs2)
        tm2 = tm2.interaction.solve().expand(treams.SphericalWaveBasis.default(3))
        assert np.all(np.abs(tm1 - tm2) < 1e-16)
