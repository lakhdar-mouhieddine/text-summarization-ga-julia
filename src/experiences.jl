# experimentations (etapes 2 et 3 de l'enonce)
# on fait varier UN parametre a la fois, les autres restent a leur valeur par defaut
# 10 runs par configuration (graines 1 a 10), sur les 4 textes
#
# lancer depuis src/ :
#   include("experiences.jl")
#   lancer_experiences()                         # tout (environ 15 min)
#   lancer_experiences(textes = ["texte1_HuggingFace.txt"])
# resultats dans ../output/experiences/

ENV["METAATAL_NO_MAIN"] = "1"
include("main.jl")

const TEXTES = ["texte1_HuggingFace.txt", "texte2_HuggingFace.txt",
                "texte3_HuggingFace.txt", "texte4_HuggingFace.txt"]

# les valeurs a tester (tableau 1 de l'enonce)
const PLAN = [
    ("nlp", "use_stopwords", [true, false]),
    ("fitness", "alpha", [0.5, 1.0, 2.0]),
    ("fitness", "beta", [0.0, 0.5, 1.0]),
    ("fitness", "gamma", [0.2, 0.3, 0.4]),
    ("ga", "pop_size", [20, 50, 100, 200]),
    ("ga", "mutation_rate", [0.01, 0.05, 0.10, 0.30]),
    ("ga", "elite_ratio", [0.25, 0.50, 0.75]),
    ("ga", "crossover", ["uniform", "onepoint"]),
    ("ga", "generations", [50, 100, 200]),
    ("convergence", "enabled", [true, false]),
    ("convergence", "patience", [5, 15, 30]),
    ("convergence", "min_delta", [1e-4, 1e-6, 1e-8]),
]

config_defaut() = TOML.parsefile(joinpath(ROOT, "config.toml"))

# decompose la fitness pour l'analyse : sim, red, ratio de phrases
function composantes(x, tfidf, tv)
    sel = findall(==(1), x); k = length(sel)
    sim = k == 0 ? 0.0 : cosine_similarity(vec(mean(tfidf[sel, :], dims = 1)), tv)
    red = 0.0
    if k >= 2
        s = 0.0
        for a in 1:k-1, b in a+1:k
            s += cosine_similarity(view(tfidf, sel[a], :), view(tfidf, sel[b], :))
        end
        red = s / (k * (k - 1) / 2)
    end
    return sim, red, k
end

function lancer_experiences(; textes = TEXTES, nruns = 10,
                            out = joinpath(ROOT, "output", "experiences", "resultats.csv"),
                            dossier_hist = joinpath(ROOT, "output", "experiences", "historiques"))
    mkpath(dirname(out)); mkpath(dossier_hist)
    isfile(out) || open(io -> println(io, "texte;section;parametre;valeur;run;fitness;sim;red;k;n;generations;temps;selection"), out, "w")
    for texte in textes
        sentences = load_sentences(joinpath(ROOT, "data", texte))
        n = length(sentences)
        tf_cache = Dict{Bool,Any}()
        for (section, param, valeurs) in PLAN, val in valeurs
            cfg = config_defaut()
            cfg[section][param] = val
            sw = cfg["nlp"]["use_stopwords"]
            tfidf, tv = get!(() -> build_tfidf(sentences; use_stopwords = sw), tf_cache, sw)
            hist_runs = Vector{Float64}[]
            for r in 1:nruns
                Random.seed!(r)
                t = @elapsed best, score, hist = genetic_algorithm(tfidf, tv, cfg)
                sim, red, k = composantes(best, tfidf, tv)
                open(out, "a") do io
                    println(io, join([texte, section, param, val, r, score, sim, red, k, n,
                                      length(hist), t, join(findall(==(1), best), ",")], ";"))
                end
                push!(hist_runs, hist)
            end
            # historiques (pour les courbes de convergence)
            open(joinpath(dossier_hist, "$(replace(texte, ".txt" => ""))__$(param)=$(val).csv"), "w") do io
                for h in hist_runs
                    println(io, join(h, ";"))
                end
            end
        end
        println("  fait : ", texte)
    end
end

# optimum exact par enumeration (seulement possible pour les petits textes : 2^n solutions)
function optimum_exhaustif(texte; use_stopwords = true, alpha = 1.0, beta = 0.5, gamma = 0.3)
    sentences = load_sentences(joinpath(ROOT, "data", texte))
    n = length(sentences)
    tfidf, tv = build_tfidf(sentences; use_stopwords = use_stopwords)
    best, bestf = Int[], -Inf
    x = zeros(Int, n)
    for code in 1:(2^n - 1)
        for i in 1:n
            x[i] = (code >> (i - 1)) & 1
        end
        f = fitness(x, tfidf, tv; alpha = alpha, beta = beta, gamma = gamma)
        if f > bestf
            bestf, best = f, copy(x)
        end
    end
    return best, bestf
end

# meme chose mais sur une plage de codes (pour couper le calcul en morceaux paralleles)
function optimum_plage(texte, lo, hi; use_stopwords = true)
    sentences = load_sentences(joinpath(ROOT, "data", texte))
    n = length(sentences)
    tfidf, tv = build_tfidf(sentences; use_stopwords = use_stopwords)
    best, bestf = Int[], -Inf
    x = zeros(Int, n)
    for code in lo:hi
        for i in 1:n
            x[i] = (code >> (i - 1)) & 1
        end
        f = fitness(x, tfidf, tv)
        if f > bestf
            bestf, best = f, copy(x)
        end
    end
    return best, bestf
end

# experiences en plus :
#  - generations sans arret anticipe (sinon l'arret se declenche avant 50 generations)
#  - configuration retenue (meilleure) comparee a la config par defaut
function experiences_complementaires(; textes = TEXTES, nruns = 10,
                                     out = joinpath(ROOT, "output", "experiences", "complementaires.csv"))
    mkpath(dirname(out))
    open(io -> println(io, "texte;experience;valeur;run;fitness;sim;red;k;n;generations;temps;selection"), out, "w")
    configs = Pair{String,Function}[]
    for g in [50, 100, 200]
        push!(configs, "generations_sans_arret=$g" => c -> (c["convergence"]["enabled"] = false; c["ga"]["generations"] = g))
    end
    push!(configs, "defaut" => c -> nothing)
    push!(configs, "retenue" => c -> (c["ga"]["pop_size"] = 200; c["convergence"]["patience"] = 30))
    for texte in textes
        sentences = load_sentences(joinpath(ROOT, "data", texte))
        n = length(sentences)
        tfidf, tv = build_tfidf(sentences)
        for (nom, modif) in configs
            cfg = config_defaut(); modif(cfg)
            exp, val = occursin("=", nom) ? split(nom, "=") : (nom, "-")
            hist_runs = Vector{Float64}[]
            for r in 1:nruns
                Random.seed!(r)
                t = @elapsed best, score, hist = genetic_algorithm(tfidf, tv, cfg)
                sim, red, k = composantes(best, tfidf, tv)
                open(out, "a") do io
                    println(io, join([texte, exp, val, r, score, sim, red, k, n, length(hist), t,
                                      join(findall(==(1), best), ",")], ";"))
                end
                push!(hist_runs, hist)
            end
            open(joinpath(ROOT, "output", "experiences", "historiques",
                          "$(replace(texte, ".txt" => ""))__$(replace(nom, "=" => "="))_compl.csv"), "w") do io
                for h in hist_runs
                    println(io, join(h, ";"))
                end
            end
        end
    end
end
