# Datasheets de datasets

Um datasheet por dataset que o projeto usa para treinar sondas, medir evidência ou verificar
viabilidade (ROADMAP §9.2). Nenhum pixel é versionado no git; os manifests com sha256 por arquivo
ficam no cache de dados e, para os conjuntos de avaliação, em `datasets/manifests/`.

| Dataset | Modalidade | Licença / termos (como obtidos) | Uso |
|---|---|---|---|
| [NIH ChestX-ray14](nih-chest-xray14.md) | RX tórax | termos do NIH | avaliação externa de pesos sem NIH no treino |
| [NIH ChestX-ray14 — rótulos adjudicados do Google](nih-cxr14-google.md) | RX tórax | imagens: termos do NIH; rótulos: licença **não conferida** | referência adjudicada (4 achados) sobre o teste oficial do NIH |
| [Open-i (Indiana)](openi.md) | RX tórax | imagens e laudos CC BY-NC-ND 4.0 | avaliação externa (itens pendentes) |
| [Shenzhen (NLM)](tb-shenzhen.md) | RX tórax | sem licença formal; não compartilhar fora do grupo | treino da sonda de TB |
| [Montgomery (NLM)](tb-montgomery.md) | RX tórax | idem | teste externo da sonda de TB |
| [ChestX-Det (Deepwise)](chestx-det.md) | RX tórax (imagens do NIH) | anotações: Apache-2.0 (LICENSE do repositório); imagens: termos do NIH | avaliação externa pendente dos xrv (pc, chex, mimic); `known` para all e nih |
| [TBX11K](tbx11k.md) | RX tórax | CC BY 4.0 | avaliação externa da sonda de TB v2 (TB x não TB, inclui doentes sem TB); sonda original excluída |
| [FracAtlas](fracatlas.md) | RX musculoesquelético | CC BY 4.0 | sonda de fratura |
| [LIDC-IDRI, radiografias](lidc-idri-rx.md) | RX tórax | CC BY 3.0 | conferência de tags DICOM (REQ-207), sem medir desempenho |
| [GRAZPEDWRI-DX](grazpedwri-dx.md) | RX punho pediátrico | CC BY 4.0 | sondas de gesso, metal, osteopenia |
| [BUSI](busi.md) | US mama | espelho não oficial; licença **não conferida** na fonte | sonda de lesão mamária (pendência) |
| [BUS-BRA](bus-bra.md) | US mama | CC BY 4.0 (Zenodo) + LICENSE no arquivo | candidato a treino/teste externo |
| [BrEaST](breast-lesions-usg.md) | US mama | CC BY 4.0 (TCIA) | candidato a teste externo |
| [Byra — esteatose](byra-fatty-liver.md) | US fígado | CC BY 4.0 (Zenodo) | sonda de esteatose |
| [Lesões hepáticas em US (Zenodo 7272660)](liver-lesion-us-7272660.md) | US fígado | CC BY 4.0 (Zenodo) | sonda de lesão hepática |
| [CAMUS](camus.md) | eco | CC BY-NC-SA 4.0, só pesquisa não comercial | referência de FE para o traçado assistido |
| [CQ500](cq500.md) | TC crânio | CC BY-NC-SA 4.0 (texto **não conferido** na fonte) | avaliação externa pendente do `totalseg-cerebral-bleed` |
| [CMMD](cmmd.md) | mamografia | CC BY 4.0 (TCIA, LICENSE no zip) | avaliação externa do mammoscreen (benigno x maligno) |
| [CBIS-DDSM](cbis-ddsm.md) | mamografia | CC BY 3.0 (TCIA, LICENSE no zip) | pré-treino do mammoscreen — **não** é externo para ele; só portões de RX |
| [CDD-CESM](cdd-cesm.md) | mamografia (CESM, baixa energia) | CC BY 4.0 (página da TCIA) | quatro medições reconciliadas. Densidade binária em A com Mammoscreen, MONAI limitado a D. Ambos os desfechos de malignidade reprovados |
| [KiTS23](kits23.md) | TC abdome | CC BY-NC-SA 4.0 | avaliação externa pré-especificada da segmentação de cistos renais do `totalseg-kidney-cysts` |
| [LNDb](lndb.md) | TC tórax | CC BY-NC-ND 4.0 (licença conflitante; vale a mais restritiva) | avaliação externa pré-especificada da detecção de nódulo pulmonar do `totalseg-lung-nodules` |
| [PleThora](plethora.md) | TC tórax | máscaras CC BY 3.0; TC do NSCLC-Radiomics CC BY-NC 3.0 | segmentação de derrame pleural do `totalseg-pleural-pericard-effusion`: medida e reprovada |
| [Colorectal-Liver-Metastases](crlm.md) | TC abdome | CC BY 4.0 (NBIA, por série) | avaliação externa pré-especificada da segmentação de lesões hepáticas do `totalseg-liver-lesions` e da atenuação hepática portal do `ct-biomarkers` |
| [Heart Dataset (Mendeley)](mendeley-heart.md) | RX tórax PA | CC BY 4.0 (Mendeley Data) | avaliação externa pré-especificada do índice cardiotorácico do `xrv-pspnet-chestxdet` |
| [AMOS 2022, TC](amos-ct.md) | TC abdome | CC BY 4.0 no Zenodo, CC-BY-SA 4.0 no dataset.json (vale a mais restritiva) | avaliação externa pré-especificada do volume esplênico do `ct-biomarkers` |
| [MSLesSeg](mslesseg.md) | RM crânio (T1w + FLAIR no MNI, sem crânio) | CC BY 4.0 (figshare) | avaliação externa pré-especificada da carga de lesão de substância branca do `lst-ai` (só medida) |
| [WAW-Glioma](waw-glioma.md) | RM crânio (T1c, T1n, T2w, T2f na grade do BraTS, sem crânio) | CC BY 4.0 (Zenodo) | avaliação externa pré-especificada das sub-regiões de glioma (WT, TC, ET) do `monai-brats` |
| [OpenSwissHCC](openswisshcc.md) | RM fígado (DCE multifásica, T2, DWI) | CC BY 4.0 (Zenodo, publicado pelos autores) | avaliação externa pré-especificada da segmentação de lesões hepáticas do `totalseg-liver-lesions-mr` |
