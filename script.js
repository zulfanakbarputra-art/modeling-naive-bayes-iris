const formPrediksi = document.getElementById("form-prediksi")
const pilihJenisNB = document.getElementById("jenis-nb")
const inputFitur = document.querySelectorAll("#form-prediksi input")
const judulHalaman = document.getElementById("judul-halaman")
const tombolPrediksi = document.getElementById("tombol-prediksi")
const infoModel = document.getElementById("info-model")
const teksSpesies = document.getElementById("hasil-spesies")
const teksKeterangan = document.getElementById("hasil-keterangan")

let dataModel
let classes, jumlah_train, jumlah_test, gaussianData, categoricalData

async function muatModel() {
    try {
        const respon = await fetch("model_nb.json", { cache: "no-store" })
        if (!respon.ok) throw new Error(`HTTP Error: ${respon.status}`)

        dataModel = await respon.json()
        classes = dataModel.classes
        jumlah_train = dataModel.jumlah_train
        jumlah_test = dataModel.jumlah_test
        gaussianData = dataModel.gaussian
        categoricalData = dataModel.categorical

        tampilkanInfoModel()
    } catch (error) {
        teksKeterangan.textContent = "File model_nb.json gagal dimuat"
        teksKeterangan.classList.add("error")
        console.error(error)
    }
}

muatModel()

const tampilkanInfoModel = () => {
    const jumlahData = jumlah_train + jumlah_test
    const persenTest = Math.round((jumlah_test / jumlahData) * 100)
    const persenTrain = 100 - persenTest
    const modeAktif = pilihJenisNB ? pilihJenisNB.value : "gaussian"
    const labelMode = modeAktif === "categorical" ? "Categorical" : "Gaussian"
    infoModel.textContent = `Train : Test = ${persenTrain}% : ${persenTest}% (${labelMode})`
}

const sinkronkanTampilanMode = () => {
    const modeAktif = pilihJenisNB ? pilihJenisNB.value : "gaussian"
    const isCategorical = modeAktif === "categorical"

    if (judulHalaman) {
        judulHalaman.textContent = isCategorical
            ? "Prediksi Spesies Iris Dengan Perhitungan Categorical"
            : "Prediksi Spesies Iris Dengan Perhitungan Gaussian"
    }

    if (tombolPrediksi) {
        tombolPrediksi.textContent = isCategorical
            ? "Prediksi Categorical"
            : "Prediksi Gaussian"
    }

    teksKeterangan.textContent = isCategorical
        ? "Isi nilai kategori/bin fitur, lalu klik Prediksi Categorical"
        : "Isi ukuran bunga, lalu klik Prediksi Gaussian"

    if (dataModel) {
        tampilkanInfoModel()
    }
}

if (pilihJenisNB) {
    pilihJenisNB.addEventListener("change", sinkronkanTampilanMode)
}

// 1. Prediksi Gaussian NB
const prediksiGaussian = (fitur) => {
    let maxLogProb = -Infinity
    let terpilih = classes[0]

    for (let i = 0; i < classes.length; i++) {
        let logProb = Math.log(gaussianData.class_prior[i])
        for (let j = 0; j < fitur.length; j++) {
            const mean = gaussianData.theta[i][j]
            const variance = gaussianData.var[i][j]
            const p = (1 / Math.sqrt(2 * Math.PI * variance)) * Math.exp(-((fitur[j] - mean) ** 2) / (2 * variance))
            logProb += Math.log(p > 0 ? p : 1e-9)
        }
        if (logProb > maxLogProb) {
            maxLogProb = logProb
            terpilih = classes[i]
        }
    }
    return terpilih
}

// 2. Prediksi Categorical NB
const prediksiCategorical = (fitur) => {
    if (!categoricalData) {
        throw new Error("Data model categorical belum tersedia di model_nb.json")
    }

    const alpha = categoricalData.alpha ?? 1.0
    const { category_count, class_count, class_log_prior } = categoricalData

    let maxLogProb = -Infinity
    let terpilih = classes[0]

    for (let i = 0; i < classes.length; i++) {
        let logProb = class_log_prior
            ? class_log_prior[i]
            : Math.log(class_count[i] / class_count.reduce((a, b) => a + b, 0))

        for (let j = 0; j < fitur.length; j++) {
            const catIndex = Math.trunc(fitur[j])
            const countsFiturKelas = category_count[j][i]
            const nCategories = countsFiturKelas.length

            // Jika nilai input berada di luar rentang kategori yang dikenal saat training, pakai 0
            const countKategori = (catIndex >= 0 && catIndex < nCategories)
                ? countsFiturKelas[catIndex]
                : 0

            const prob = (countKategori + alpha) / (class_count[i] + alpha * nCategories)
            logProb += Math.log(prob > 0 ? prob : 1e-9)
        }

        if (logProb > maxLogProb) {
            maxLogProb = logProb
            terpilih = classes[i]
        }
    }
    return terpilih
}

const singkatNama = (spesies) => spesies.replace("Iris-", "")

formPrediksi.addEventListener("submit", (e) => {
    e.preventDefault()

    if (!dataModel) {
        alert("Model belum dimuat.")
        return
    }

    const fitur = []
    for (const input of inputFitur) {
        fitur.push(parseFloat(input.value))
    }

    const modeAktif = pilihJenisNB ? pilihJenisNB.value : "gaussian"

    try {
        if (modeAktif === "categorical") {
            const hasilC = prediksiCategorical(fitur)
            teksSpesies.textContent = "Hasil Prediksi Model:"
            teksKeterangan.textContent = `CategoricalNB: ${singkatNama(hasilC)}`
        } else {
            const hasilG = prediksiGaussian(fitur)
            teksSpesies.textContent = "Hasil Prediksi Model:"
            teksKeterangan.textContent = `GaussianNB: ${singkatNama(hasilG)}`
        }
    } catch (error) {
        teksSpesies.textContent = ""
        teksKeterangan.textContent = error.message
        console.error(error)
    }
})