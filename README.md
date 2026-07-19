# Segmentação Semântica de Dentes em Imagens de Raio-X Panorâmico

O objetivo deste estudo é a segmentação semântica automática e a medição do comprimento total dos dentes em uma única imagem de raio-X panorâmico, usando um modelo de deep learning U-Net combinado com análise de imagem binária, para fornecer informações diagnósticas úteis no manejo de distúrbios, doenças e condições dentárias.

[***Experimente a demo no Hugging Face***](https://huggingface.co/spaces/SerdarHelli/Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net)

## Dataset Original

Referência do dataset - H. Abdi, S. Kasaei, and M. Mehdizadeh, "Automatic segmentation of mandible in panoramic x-ray," J. Med. Imaging, vol. 2, no. 4, p. 44003, 2015

[Link do dataset (apenas imagens originais).](https://data.mendeley.com/datasets/hxt48yk462/1)

## Uso Básico

Para o uso básico, você pode treinar seu próprio modelo com o `Main.ipynb` — basta rodar célula por célula.

Para rodar localmente (fora do Google Colab), use o `run_pipeline.py`, que já vem ajustado para caminhos locais:

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy pillow opencv-python-headless scikit-image pandas scipy imutils natsort matplotlib scikit-learn tensorflow albumentations
python3 run_pipeline.py
```

Os resultados (modelo treinado, gráficos de treino, predições e contagem de dentes) são salvos na pasta `results/`.

*****Exemplos de Saída do Modelo*****

<img src="https://github.com/SerdarHelli/Semantic-Segmentation-of-Teeth-in-Panoramic-X-ray-Image/blob/master/Viewing_Estimations/Figures/example.png" alt="Resultados" width="1024" height="512">

*****Exemplo de Saída Final*****

<img src="https://github.com/SerdarHelli/Semantic-Segmentation-of-Teeth-in-Panoramic-X-ray-Image/blob/master/Viewing_Estimations/Figures/exampleofcca.png" alt="Resultados" width="1024" height="512">

*****Arquitetura*****

<img src="https://github.com/SerdarHelli/Semantic-Segmentation-of-Teeth-in-Panoramic-X-ray-Image/blob/master/Viewing_Estimations/Figures/Architecture.png" alt="Resultados" width="1024" height="512">

### Artigo Original

[Os autores deste artigo são Selahattin Serdar Helli e Andaç Hamamcı, do Departamento de Engenharia Biomédica, Faculdade de Engenharia, Universidade Yeditepe, Istambul, Turquia](https://dergipark.org.tr/tr/pub/dubited/issue/68307/950568)

### Citação (BibTeX)
 ```
@article{helli10tooth,
  title={Tooth Instance Segmentation on Panoramic Dental Radiographs Using U-Nets and Morphological Processing},
  author={HELL{\.I}, Serdar and HAMAMCI, Anda{\c{c}}},
  journal={D{\"u}zce {\"U}niversitesi Bilim ve Teknoloji Dergisi},
  volume={10},
  number={1},
  pages={39--50}
}
 ```

---

*Repositório traduzido e adaptado para execução local em pt-BR a partir do original de [SerdarHelli](https://github.com/SerdarHelli/Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net). Todos os créditos científicos são dos autores originais.*
